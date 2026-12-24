/**
 * @file SeriesReportTest.cpp
 * @brief GoogleTest verification of the text of the report on a recorded signal. Host only; no GPU is needed.
 */

#include <gtest/gtest.h>

#include <sstream>

#include "ODE/series/analysis/SeriesReport.h"
#include "common/SeriesTestSettings.h"
#include "common/TestSignals.h"
#include "common/TextChecks.h"

using namespace series;
using namespace test_signals;
using test_text::contains;

/// A signal that was not analysed is said not to have been, with the reason, and has no dimension or exponent in the summary.
TEST(SeriesReportTest, ASignalThatWasNotAnalysedSaysWhy) {
    SignalAnalysis a;
    a.problem = "the signal is constant";
    std::ostringstream out;
    writeSignalReport(out, {1, a}, 0.0, false);
    EXPECT_TRUE(contains(out.str(), "Not analysed: the signal is constant"));
    EXPECT_EQ(dimensionText(a), "-");
    EXPECT_EQ(exponentText(a), "-");
}

/// The report of a Lorenz signal gives the dimension, the false neighbours and the exponent in words that name them.
TEST(SeriesReportTest, TheReportOfALorenzSignalNamesWhatItFound) {
    const SignalAnalysis a = analyzeSignal(sharedLorenz(), 0, quickSettings());
    ASSERT_TRUE(a.analysed) << a.problem;
    std::ostringstream out;
    writeSignalReport(out, {1, a}, 1000.0, false);
    const std::string text = out.str();
    EXPECT_TRUE(contains(text, "Signal 1 (column 2 of the file)"));
    EXPECT_TRUE(contains(text, "=> D2 = 2."));
    EXPECT_TRUE(contains(text, "False nearest neighbours (percent) by m:"));
    EXPECT_TRUE(contains(text, "largest Lyapunov exponent = 0."));
    EXPECT_TRUE(contains(text, "Lyapunov time"));
    EXPECT_TRUE(contains(text, "better measure of its uncertainty"));
    EXPECT_FALSE(contains(text, "mean ln(distance)")) << "the curve is listed only when asked for";
}

/// The divergence curve is listed when asked for.
TEST(SeriesReportTest, TheCurveIsListedWhenAskedFor) {
    const SignalAnalysis a = analyzeSignal(sharedLorenz(), 0, quickSettings());
    std::ostringstream out;
    writeSignalReport(out, {1, a}, 1000.0, true);
    EXPECT_TRUE(contains(out.str(), "mean ln(distance)"));
}

/// A periodic signal is reported as having no exponential divergence, in words that say why.
TEST(SeriesReportTest, ARegularSignalIsSaidToHaveNoDivergence) {
    const SignalAnalysis a = analyzeSignal(sineSeries(100000, 0.01, 7.123456789), 0, quickSettings());
    std::ostringstream out;
    writeSignalReport(out, {1, a}, 1000.0, false);
    EXPECT_TRUE(contains(out.str(), "do not part exponentially"));
    EXPECT_EQ(exponentText(a), "0 (regular)");
}

/// Noise is reported as not saturating, without an exponent.
TEST(SeriesReportTest, NoiseIsSaidNotToSaturate) {
    const SignalAnalysis a = analyzeSignal(noiseSeries(20000, 0.01, 4), 0, quickSettings());
    std::ostringstream out;
    writeSignalReport(out, {1, a}, 0.0, false);
    EXPECT_TRUE(contains(out.str(), "does not saturate"));
    EXPECT_EQ(dimensionText(a), "not saturated");
    EXPECT_EQ(exponentText(a), "-");
}

/// The summary has a line for each signal, and the window table has a line for each window.
TEST(SeriesReportTest, SummaryAndWindowTables) {
    const SignalAnalysis a = analyzeSignal(sharedLorenz(), 0, quickSettings());
    std::ostringstream summary;
    writeSummary(summary, {{1, a}, {3, a}});
    EXPECT_TRUE(contains(summary.str(), "Summary"));
    EXPECT_TRUE(contains(summary.str(), "     1   "));
    EXPECT_TRUE(contains(summary.str(), "     3   "));
    std::ostringstream table;
    writeWindowTable(table, "Three windows", {{0.0, 10.0, a}, {10.0, 20.0, a}, {20.0, 30.0, SignalAnalysis{}}});
    EXPECT_TRUE(contains(table.str(), "Three windows"));
    EXPECT_TRUE(contains(table.str(), "20"));
}
