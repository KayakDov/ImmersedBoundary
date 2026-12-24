/**
 * @file SeriesAnalyzerTest.cpp
 * @brief GoogleTest verification of the analysis of one recorded signal as a whole: what is found for signals of known dimension and
 * exponent, and what the reader is warned about. Host only; no GPU is needed.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <string>

#include "ODE/series/analysis/SeriesAnalyzer.h"
#include "common/SeriesTestSettings.h"
#include "common/TestSignals.h"

using namespace series;
using namespace test_signals;

namespace {

/// @return The first 30000 rows of the shared Lorenz series, for the tests that do not need all of it.
const RecordedSeries& shortLorenz() {
    static const RecordedSeries part = sharedLorenz().slice(0, 30000);
    return part;
}

/// @return The first column of the short Lorenz series, with `slope` per row added to it.
RecordedSeries withDrift(double slope) {
    std::vector<double> drifting = shortLorenz().signal(0);
    for (size_t k = 0; k < drifting.size(); ++k) drifting[k] += slope * static_cast<double>(k);
    return RecordedSeries::fromColumns(shortLorenz().times(), {drifting});
}

/// @return Whether one of the notes of the analysis contains `text`.
bool hasNote(const SignalAnalysis& a, const std::string& text) {
    return std::any_of(a.notes.begin(), a.notes.end(), [&](const std::string& note) { return note.find(text) != std::string::npos; });
}

}  // namespace

/// The recommended settings start from the threads that are asked for and are never below one.
TEST(SeriesAnalyzerTest, TheRecommendedSettingsHaveAtLeastOneThread) {
    EXPECT_EQ(AnalysisSettings::recommended(6).threads, 6u);
    EXPECT_EQ(AnalysisSettings::recommended(0).threads, 1u);
}

/// The Lorenz signal x gives its correlation dimension, the dimension of the vectors that unfolds it and its largest exponent.
TEST(SeriesAnalyzerTest, AnalysesALorenzSignal) {
    const SignalAnalysis a = analyzeSignal(sharedLorenz(), 0, quickSettings());
    ASSERT_TRUE(a.analysed) << a.problem;
    ASSERT_TRUE(a.verdict.saturated);
    EXPECT_NEAR(a.verdict.dimension, 2.05, 0.2);
    EXPECT_GE(a.falseDimension, 3u);
    EXPECT_LE(a.falseDimension, 4u);
    ASSERT_TRUE(a.lyapunovComputed);
    ASSERT_TRUE(a.fit.found);
    EXPECT_NEAR(a.fit.rate, 0.9056, 0.12);
    EXPECT_GE(a.exponentsElsewhere.size(), 3u) << "the exponent is found again with other delays and dimensions";
    for (double other : a.exponentsElsewhere) EXPECT_NEAR(other, 0.9056, 0.3);
    EXPECT_GT(a.independentPoints, 1000);
    EXPECT_TRUE(a.notes.empty()) << a.notes.front();
}

/// The delay is the factor times the decorrelation time unless a delay is given, which then wins.
TEST(SeriesAnalyzerTest, TheDelayFollowsTheSettings) {
    AnalysisSettings settings = quickSettings();
    const SignalAnalysis byFactor = analyzeSignal(shortLorenz(), 0, settings);
    EXPECT_NEAR(byFactor.delayTime, 1.5 * byFactor.scales.decorrelationTime, 0.06);
    settings.delayTime = 0.6;
    EXPECT_NEAR(analyzeSignal(shortLorenz(), 0, settings).delayTime, 0.6, 0.06);
}

/// A signal that is constant is reported as not analysed, with the reason, and is not an error.
TEST(SeriesAnalyzerTest, AConstantSignalIsReportedNotThrown) {
    const RecordedSeries constant = sampled([](double, size_t) { return 4.0; }, 5000, 0.01);
    const SignalAnalysis a = analyzeSignal(constant, 0, quickSettings());
    EXPECT_FALSE(a.analysed);
    EXPECT_NE(a.problem.find("constant"), std::string::npos);
}

/// A record that covers too few decorrelation times is analysed, with a warning that it is too short.
TEST(SeriesAnalyzerTest, AShortRecordGetsAWarning) {
    const RecordedSeries shortRecord = lorenzSeries(1500, 0.01);
    const SignalAnalysis a = analyzeSignal(shortRecord, 0, quickSettings());
    ASSERT_TRUE(a.analysed) << a.problem;
    EXPECT_TRUE(hasNote(a, "decorrelation times"));
}

/// A signal that drifts is analysed, with a warning that it is not stationary.
TEST(SeriesAnalyzerTest, ADriftingSignalGetsAWarning) {
    const SignalAnalysis a = analyzeSignal(withDrift(0.0005), 0, quickSettings());
    ASSERT_TRUE(a.analysed) << a.problem;
    EXPECT_TRUE(hasNote(a, "not stationary"));
}

/// A signal that drifts so far that it cannot be analysed is refused with a reason that says it may still be settling.
TEST(SeriesAnalyzerTest, ASignalThatDriftsTooFarSaysItMayStillBeSettling) {
    const SignalAnalysis a = analyzeSignal(withDrift(0.002), 0, quickSettings());
    ASSERT_FALSE(a.analysed);
    EXPECT_NE(a.problem.find("may still be settling"), std::string::npos) << a.problem;
}

/// A signal that does not drift and cannot be analysed is refused without a word about settling.
TEST(SeriesAnalyzerTest, AConstantSignalIsNotSaidToBeSettling) {
    const RecordedSeries constant = sampled([](double, size_t) { return 4.0; }, 5000, 0.01);
    EXPECT_EQ(analyzeSignal(constant, 0, quickSettings()).problem.find("settling"), std::string::npos);
}

/// Noise is analysed, with a warning that no low dimensional structure was found, and no exponent is claimed.
TEST(SeriesAnalyzerTest, NoiseIsReportedAsHavingNoStructure) {
    const SignalAnalysis a = analyzeSignal(noiseSeries(20000, 0.01, 21), 0, quickSettings());
    ASSERT_TRUE(a.analysed) << a.problem;
    EXPECT_FALSE(a.verdict.saturated);
    EXPECT_EQ(a.falseDimension, 0u);
    EXPECT_FALSE(a.lyapunovComputed);
    EXPECT_TRUE(hasNote(a, "no low dimensional structure"));
}

/// A periodic signal is found to be a curve with no divergence: dimension 1, and no exponent but zero.
TEST(SeriesAnalyzerTest, APeriodicSignalHasNoDivergence) {
    const SignalAnalysis a = analyzeSignal(sineSeries(100000, 0.01, 7.123456789), 0, quickSettings());
    ASSERT_TRUE(a.analysed) << a.problem;
    EXPECT_EQ(a.falseDimension, 2u);
    ASSERT_TRUE(a.lyapunovComputed);
    EXPECT_FALSE(a.fit.found);
    EXPECT_LT(a.fit.rise, 0.7);
}

/// When the exponent is fitted between times that are given, those are the times used.
TEST(SeriesAnalyzerTest, TheFitTimesCanBeGiven) {
    AnalysisSettings settings = quickSettings();
    settings.fitTimes = std::make_pair(0.5, 2.0);
    const SignalAnalysis a = analyzeSignal(sharedLorenz(), 0, settings);
    ASSERT_TRUE(a.fit.found);
    EXPECT_NEAR(a.fit.fromTime, 0.5, 0.1);
    EXPECT_NEAR(a.fit.toTime, 2.0, 0.1);
    EXPECT_NEAR(a.fit.rate, 0.9056, 0.2);
}

/// The dimension of the vectors for the divergence can be given, which then wins over what the other results suggest.
TEST(SeriesAnalyzerTest, TheDimensionForTheDivergenceCanBeGiven) {
    AnalysisSettings settings = quickSettings();
    settings.lyapunovDimension = 5;
    EXPECT_EQ(analyzeSignal(sharedLorenz(), 0, settings).curve.dimension, 5u);
}

/// What is found does not depend on how many threads work.
TEST(SeriesAnalyzerTest, TheThreadsDoNotChangeTheResult) {
    AnalysisSettings one = quickSettings(), three = quickSettings();
    one.threads = 1;
    three.threads = 3;
    const SignalAnalysis a = analyzeSignal(shortLorenz(), 2, one), b = analyzeSignal(shortLorenz(), 2, three);
    EXPECT_DOUBLE_EQ(a.verdict.dimension, b.verdict.dimension);
    EXPECT_NEAR(a.fit.rate, b.fit.rate, 1e-9) << "the sums are added in another order";
    EXPECT_EQ(a.falseDimension, b.falseDimension);
}
