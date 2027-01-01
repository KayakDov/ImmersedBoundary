/**
 * @file SimulationConfigStartUpTest.cpp
 * @brief GoogleTest suite for the start-up of a fresh run: the two settings of the numerics section that give it, the combinations that the
 * configuration refuses, and the two configurations that a run makes from it, one for the start-up and one for what follows.
 *
 * The configurations are written as JSON text and loaded as a person's file would be, so these tests go through the table that documents
 * the settings as well as through the loader. The last suite counts the steps that a time takes, which the start-up and a run count alike.
 */
#include <gtest/gtest.h>

#include <string>
#include <utility>
#include <vector>

#include "common/TextChecks.h"
#include "common/ThrownErrors.h"
#include "config/SimulationConfig.h"

namespace {

using test_errors::runtimeErrorOf;
using test_text::contains;

constexpr double kRunsTimeStep = 0.002;

/// @return The text of the start-up settings that give the time step `step` and the time `total`, each as the text of a JSON value, with a comma before the first.
std::string startUp(const std::string& step, const std::string& total) {
    return ", \"start_up_time_step_size\": " + step + ", \"start_up_total_time\": " + total;
}

/// @return A configuration with only what is required, a run time step of 0.002, `numericsEnding` after the run's time and `restartSection` as the text of the restart section (or empty for none).
std::string configWith(const std::string& numericsEnding, const std::string& restartSection) {
    return R"({
  "grid_length": { "x": 8, "y": 8, "z": 8 },
  "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
  "numerics": { "time_step_size": 0.002, "total_time": 0.01)" + numericsEnding + R"( },
  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" })" +
           (restartSection.empty() ? "" : ",\n  \"restart\": " + restartSection) + "\n}";
}

/// @return The configuration that a file with the start-up settings `numericsEnding` and the restart section `restartSection` gives.
SimulationConfig load(const std::string& numericsEnding, const std::string& restartSection = "") {
    return SimulationConfig::loadFromText(configWith(numericsEnding, restartSection), "the test");
}

/// @return What loading the file says is wrong with it, or an empty string if it loads.
std::string problemsOf(const std::string& numericsEnding, const std::string& restartSection = "") {
    return runtimeErrorOf([&] { load(numericsEnding, restartSection); });
}

/// @return The configuration of a run that takes a start-up of 20 time units at the time step 0.001.
SimulationConfig withTheUsualStartUp() { return load(startUp("0.001", "20")); }

/// @return The configuration of a measurement of 2 exponents that takes the usual start-up and ends early once the latest 10 estimates, kept every 100 intervals, differ by less than 0.001.
SimulationConfig aMeasurementThatMayEndEarlyWithTheUsualStartUp() {
    SimulationConfig config = withTheUsualStartUp();
    config.lyapunov = LyapunovSettings{2, 500, 1.0, 100};
    config.epsConvergence = 1e-3;
    config.lyapunov.settleEveryIntervals = 100;
    config.lyapunov.settleEstimatesCompared = 10;
    return config;
}

} // namespace

TEST(StartUpConfigTest, WithoutTheTwoSettingsTheRunHasNoStartUp) {
    const SimulationConfig config = load("");
    EXPECT_FALSE(config.hasStartUp());
    EXPECT_EQ(config.startUpSteps(), 0);
    EXPECT_EQ(config.startUpTimeStep, 0.0);
    EXPECT_EQ(config.startUpDuration, 0.0);
}

TEST(StartUpConfigTest, TwoNumbersAreReadAndGiveTheStepsOfTheStartUp) {
    const SimulationConfig config = withTheUsualStartUp();
    EXPECT_TRUE(config.hasStartUp());
    EXPECT_EQ(config.startUpTimeStep, 0.001);
    EXPECT_EQ(config.startUpDuration, 20.0);
    EXPECT_EQ(config.startUpSteps(), 20000);
}

TEST(StartUpConfigTest, ATimeThatIsNotAWholeNumberOfStepsEndsWithTheStepThatReachesIt) {
    EXPECT_EQ(load(startUp("0.0015", "20")).startUpSteps(), 13334) << "20 / 0.0015 = 13333.3, and the 13334th step is the first whose clock is not below 20";
    EXPECT_EQ(load(startUp("0.0015", "20.00075")).startUpSteps(), 13334) << "20.00075 / 0.0015 = 13333.8";
}

TEST(StartUpConfigTest, TheStepsOfTheStartUpAreThoseThatARunOfThatTimeAndStepTakes) {
    const SimulationConfig config = withTheUsualStartUp();
    EXPECT_EQ(config.startUpSteps(), SimulationConfig::stepsToCover(config.startUpDuration, config.startUpTimeStep));
}

TEST(StartUpConfigTest, ZeroAndFalseAreInterchangeableAndMeanNoStartUp) {
    for (const std::string& step : {"false", "0"})
        for (const std::string& total : {"false", "0"}) {
            SCOPED_TRACE(step + " and " + total);
            EXPECT_FALSE(load(startUp(step, total)).hasStartUp());
        }
}

TEST(StartUpConfigTest, OneSettingWithoutTheOtherIsRefusedAndTheMessageNamesBoth) {
    const std::vector<std::pair<std::string, std::string>> halves = {{"0.001", "false"}, {"0.001", "0"}, {"false", "20"}, {"0", "20"}};
    for (const auto& [step, total] : halves) {
        SCOPED_TRACE(step + " and " + total);
        const std::string problem = problemsOf(startUp(step, total));
        EXPECT_TRUE(contains(problem, "numerics.start_up_time_step_size")) << problem;
        EXPECT_TRUE(contains(problem, "numerics.start_up_total_time")) << problem;
        EXPECT_TRUE(contains(problem, "Give both, or neither.")) << problem;
    }
}

TEST(StartUpConfigTest, AStartUpStepThatIsNotBelowTheRunsIsRefusedAndOneBelowItIsAccepted) {
    for (const std::string& step : {"0.002", "0.003", "1.0"}) {
        SCOPED_TRACE(step);
        EXPECT_TRUE(contains(problemsOf(startUp(step, "20")), "is not below numerics.time_step_size, 0.002"));
    }
    EXPECT_EQ(problemsOf(startUp("0.0019", "20")), "");
}

TEST(StartUpConfigTest, ANegativeNumberIsRefusedForEitherSetting) {
    EXPECT_TRUE(contains(problemsOf(startUp("-0.001", "20")), "numerics.start_up_time_step_size must be greater than 0"));
    EXPECT_TRUE(contains(problemsOf(startUp("0.001", "-20")), "numerics.start_up_total_time must be greater than 0"));
}

TEST(StartUpConfigTest, ARunThatResumesFromAFileTakesNoStartUpAndTheMessageSaysSo) {
    const std::string restart = R"({ "resume_from_this_restart_file": "/data/run/checkpoint.cfdc" })";
    const std::string problem = problemsOf(startUp("0.001", "20"), restart);
    EXPECT_TRUE(contains(problem, "numerics.start_up_time_step_size and numerics.start_up_total_time are numbers")) << problem;
    EXPECT_TRUE(contains(problem, "restart.resume_from_this_restart_file")) << problem;
    EXPECT_TRUE(contains(problem, "Set both to false.")) << problem;
}

TEST(StartUpConfigTest, ARunThatResumesFromAFileIsAcceptedWhenTheStartUpIsOff) {
    const std::string restart = R"({ "resume_from_this_restart_file": "/data/run/checkpoint.cfdc" })";
    EXPECT_EQ(problemsOf(startUp("false", "false"), restart), "");
    EXPECT_EQ(problemsOf("", restart), "");
}

TEST(StartUpConfigTest, TheStartUpIsTheRunWithTheStartUpsOwnTimeStepAndTimeThatDoesNotStopEarlyAndWritesNoConvDdd) {
    const SimulationConfig run = withTheUsualStartUp();
    const SimulationConfig start = run.forTheStartUp();
    EXPECT_EQ(start.timeStep, 0.001);
    EXPECT_EQ(start.runDuration, 20.0);
    EXPECT_EQ(start.epsConvergence, 0.0) << "a start-up takes all its time, however calm the flow becomes";
    EXPECT_FALSE(start.alsoWriteConvDdd);
    EXPECT_FALSE(start.hasStartUp()) << "a start-up has no start-up before it";
    EXPECT_EQ(start.gridIntervals.x, run.gridIntervals.x);
    EXPECT_EQ(start.grashof, run.grashof);
    EXPECT_EQ(start.precision, run.precision);
}

TEST(StartUpConfigTest, TheStartUpOfAMeasurementThatMayEndEarlyComparesNoEstimatesAsItHasNoResidualToStopBelow) {
    const SimulationConfig run = aMeasurementThatMayEndEarlyWithTheUsualStartUp();
    ASSERT_TRUE(run.comparesEstimates());
    const SimulationConfig start = run.forTheStartUp();
    EXPECT_FALSE(start.comparesEstimates());
    EXPECT_FALSE(start.lyapunov.givesSomeOfHowToCompare()) << "the settings that compare estimates are given with a residual to stop below, or not at all";
    EXPECT_EQ(start.lyapunov.numExponents, run.lyapunov.numExponents) << "the rest of the measurement is as it was";
    EXPECT_TRUE(run.comparesEstimates()) << "the original is not changed";
}

TEST(StartUpConfigTest, AConfigurationWithoutEarlyStopKeepsEverythingElse) {
    const SimulationConfig early = aMeasurementThatMayEndEarlyWithTheUsualStartUp();
    const SimulationConfig late = early.withoutEarlyStop();
    EXPECT_EQ(late.epsConvergence, 0.0);
    EXPECT_FALSE(late.lyapunov.givesSomeOfHowToCompare());
    EXPECT_EQ(late.timeStep, early.timeStep);
    EXPECT_EQ(late.runDuration, early.runDuration);
    EXPECT_EQ(late.startUpSteps(), early.startUpSteps());
    EXPECT_EQ(late.lyapunov.stepsPerInterval, early.lyapunov.stepsPerInterval);
    EXPECT_GT(early.epsConvergence, 0.0) << "the original is not changed";
}

TEST(StartUpConfigTest, WhatFollowsTheStartUpKeepsTheRunsTimeStepAndTimeAndResumesFromTheCheckpointWithItsClock) {
    SimulationConfig run = withTheUsualStartUp();
    run.restartResetClock = true;
    const SimulationConfig after = run.afterTheStartUp("/data/run/start_up/checkpoint.cfdc");
    EXPECT_EQ(after.timeStep, kRunsTimeStep);
    EXPECT_EQ(after.runDuration, 0.01);
    ASSERT_TRUE(after.restartFile.has_value());
    EXPECT_EQ(*after.restartFile, "/data/run/start_up/checkpoint.cfdc");
    EXPECT_FALSE(after.restartResetClock) << "the clock of the checkpoint is the time of the start-up, and the run goes on from it";
    EXPECT_FALSE(after.hasStartUp()) << "the start-up is taken once";
}

TEST(StartUpConfigTest, WritingIntoAFolderChangesOnlyWhereTheFilesGo) {
    const SimulationConfig run = withTheUsualStartUp();
    const SimulationConfig moved = run.writingInto("/data/run/start_up");
    EXPECT_EQ(moved.outputDirectory, "/data/run/start_up");
    EXPECT_EQ(moved.timeStep, run.timeStep);
    EXPECT_EQ(moved.startUpSteps(), run.startUpSteps());
    EXPECT_EQ(run.outputDirectory, ".") << "the original is not changed";
}

TEST(StartUpConfigTest, WithoutAStartUpTheRunKeepsEverythingElse) {
    const SimulationConfig run = withTheUsualStartUp();
    const SimulationConfig plain = run.withoutStartUp();
    EXPECT_FALSE(plain.hasStartUp());
    EXPECT_EQ(plain.timeStep, run.timeStep);
    EXPECT_EQ(plain.runDuration, run.runDuration);
    EXPECT_TRUE(run.hasStartUp()) << "the original is not changed";
}

TEST(StepsToCoverTest, StepsAreCountedAsTheRunCountsThemNotAsAQuotient) {
    EXPECT_EQ(SimulationConfig::stepsToCover(0.1, 1e-4), 1000);
    EXPECT_EQ(SimulationConfig::stepsToCover(5.5e-4, 1e-4), 6) << "the sixth step is the first whose clock is not below the end time";
    EXPECT_EQ(SimulationConfig::stepsToCover(1.5e-4, 1e-4), 2);
    EXPECT_EQ(SimulationConfig::stepsToCover(1.0, 0.25), 4);
    EXPECT_EQ(SimulationConfig::stepsToCover(1.0, 0.5), 2);
    EXPECT_EQ(SimulationConfig::stepsToCover(0.3, 0.1), 3) << "0.1 + 0.1 + 0.1 is 0.30000000000000004, which is not below 0.3";
    EXPECT_EQ(SimulationConfig::stepsToCover(0.3, 1e-4), 3001) << "3000 additions of 1e-4 give a clock just below 0.3, so the run takes a 3001st step; the quotient 0.3 / 1e-4 is 2999.9999999999995, "
                                               "and a run of some thousands of steps is stepped through to be counted, not counted by its quotient";
    EXPECT_EQ(SimulationConfig::stepsToCover(0.0025, 1e-4), 26) << "25 additions of 1e-4 give 0.0024999999999999996, which is below 0.0025, so the run takes a 26th step; the quotient 0.0025 / 1e-4 is 25";
}

TEST(StepsToCoverTest, ARunTakesAtLeastOneStepWhateverItsDuration) {
    EXPECT_EQ(SimulationConfig::stepsToCover(0.0, 1e-4), 1) << "the run steps, then looks at the clock";
    EXPECT_EQ(SimulationConfig::stepsToCover(1e-4, 1e-4), 1);
    EXPECT_EQ(SimulationConfig::stepsToCover(1e-9, 1e-4), 1);
}

TEST(StepsToCoverTest, AVeryLongRunIsCountedByItsQuotient) {
    const long long steps = SimulationConfig::stepsToCover(1e9, 1e-4);
    EXPECT_NEAR((double)steps, 1e13, 1e13 * 1e-9) << "ten trillion steps are not stepped through to be counted";
}
