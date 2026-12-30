/**
 * @file ResidualsTest.cpp
 * @brief GoogleTest verification of Residuals::worst(), the value the convergence test compares with its tolerance, and of the rule that says
 * at which steps a run measures its residuals at all.
 */

#include <gtest/gtest.h>
#include <limits>
#include <vector>
#include "config/SimulationConfig.h"
#include "physics/Residuals.h"

namespace {

const double kNaN = std::numeric_limits<double>::quiet_NaN();

/// @return Residuals that hold these numbers.
Residuals<double> residuals(double vx, double vy, double vz, double temperature, double pressureCorrection) {
    return Residuals<double>{XYZ<double>(vx, vy, vz), temperature, pressureCorrection};
}

} // namespace

TEST(ResidualsTest, WorstIsTheLargestVelocityOrTemperatureResidual) {
    EXPECT_EQ(residuals(5, 1, 2, 3, 0.0).worst(), 5.0);
    EXPECT_EQ(residuals(1, 5, 2, 3, 0.0).worst(), 5.0);
    EXPECT_EQ(residuals(1, 2, 5, 3, 0.0).worst(), 5.0);
    EXPECT_EQ(residuals(1, 2, 3, 5, 0.0).worst(), 5.0);
}

TEST(ResidualsTest, PressureCorrectionDoesNotCount) {
    EXPECT_EQ(residuals(1, 2, 3, 4, 100.0).worst(), 4.0);
}

TEST(ResidualsTest, WorstIsNaNWhenAnyResidualIsNaN) {
    EXPECT_TRUE(std::isnan(residuals(kNaN, 1, 2, 3, 0.0).worst()));
    EXPECT_TRUE(std::isnan(residuals(1, kNaN, 2, 3, 0.0).worst()));
    EXPECT_TRUE(std::isnan(residuals(1, 2, kNaN, 3, 0.0).worst()));
    EXPECT_TRUE(std::isnan(residuals(1, 2, 3, kNaN, 0.0).worst()));
}

TEST(ResidualsTest, ANaNResidualNeverPassesAConvergenceTest) {
    EXPECT_FALSE(residuals(1e-9, kNaN, 1e-9, 1e-9, 0.0).worst() < 1e-6);
}

TEST(ResidualsTest, TheResidualsAreFiniteWhenEveryNumberIs) {
    EXPECT_TRUE(residuals(5, 1, 2, 3, 0.5).areFinite());
    EXPECT_TRUE(residuals(0, 0, 0, 0, 0).areFinite());
}

TEST(ResidualsTest, ANaNInAnyOfTheFiveResidualsMakesThemNotFinite) {
    EXPECT_FALSE(residuals(kNaN, 1, 2, 3, 0.0).areFinite());
    EXPECT_FALSE(residuals(1, kNaN, 2, 3, 0.0).areFinite());
    EXPECT_FALSE(residuals(1, 2, kNaN, 3, 0.0).areFinite());
    EXPECT_FALSE(residuals(1, 2, 3, kNaN, 0.0).areFinite());
    EXPECT_FALSE(residuals(1, 2, 3, 4, kNaN).areFinite()) << "the pressure correction does not count in the stop test, but a flow that is NaN has it NaN too";
}

TEST(ResidualsTest, AnInfiniteResidualMakesThemNotFinite) {
    const double infinity = std::numeric_limits<double>::infinity();
    EXPECT_FALSE(residuals(infinity, 1, 2, 3, 0.0).areFinite());
    EXPECT_FALSE(residuals(1, 2, 3, 4, infinity).areFinite());
}

/// @return The numbers, from 1 to `steps`, of the steps at which `config` says that something uses the residuals.
std::vector<int> stepsThatUseResiduals(const SimulationConfig& config, int steps) {
    std::vector<int> used;
    for (int step = 1; step <= steps; ++step)
        if (config.usesResidualsAtStep(step)) used.push_back(step);
    return used;
}

/// While the stop test is on, which it is at any threshold above 0, it looks at the residuals of every step, whether or not a report is printed.
TEST(ResidualMeasurementRuleTest, EveryStepUsesTheResidualsWhileTheStopTestIsOn) {
    SimulationConfig config;
    config.epsConvergence = 1e-6;
    config.printEvery = 1000;
    EXPECT_EQ(stepsThatUseResiduals(config, 6), (std::vector<int>{1, 2, 3, 4, 5, 6}));
    config.epsConvergence = 1e-300;
    EXPECT_EQ(stepsThatUseResiduals(config, 3), (std::vector<int>{1, 2, 3}));
}

/// With the stop test off, which is a threshold of 0, only the steps that print a progress report use the residuals, and they are the steps whose number is a multiple of the interval.
TEST(ResidualMeasurementRuleTest, OnlyTheStepsThatReportUseTheResidualsWhileTheStopTestIsOff) {
    SimulationConfig config;
    config.epsConvergence = 0.0;
    config.printEvery = 3;
    EXPECT_EQ(stepsThatUseResiduals(config, 10), (std::vector<int>{3, 6, 9}));
    config.printEvery = 1;
    EXPECT_EQ(stepsThatUseResiduals(config, 4), (std::vector<int>{1, 2, 3, 4}));
    config.printEvery = 1000;
    EXPECT_TRUE(stepsThatUseResiduals(config, 999).empty()) << "a run of fewer steps than the interval, with the stop test off, measures nothing";
    EXPECT_EQ(stepsThatUseResiduals(config, 1000), (std::vector<int>{1000}));
}

/// A step that reports has residuals to report, so the rule for reporting and the rule for measuring cannot part: wherever the report prints, the residuals are used.
TEST(ResidualMeasurementRuleTest, EveryStepThatReportsUsesTheResiduals) {
    SimulationConfig config;
    for (double threshold : {0.0, 1e-6})
        for (int interval : {1, 2, 7, 1000}) {
            config.epsConvergence = threshold;
            config.printEvery = interval;
            for (int step = 1; step <= 2100; ++step) {
                if (!config.reportsAtStep(step)) continue;
                ASSERT_TRUE(config.usesResidualsAtStep(step)) << "step " << step << ", interval " << interval << ", threshold " << threshold;
            }
        }
}
