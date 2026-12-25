/**
 * @file SpeedMeasurementTest.cu
 * @brief GoogleTest verification of the rehearsal that a file that says "check_settings" (program.what_to_do_with_this_file) has after it has reported its settings and what the run
 * needs: that a rehearsal takes the steps its plan asks for and times each of them, that it writes nothing and creates no folder, that it fails where the run would fail, that the
 * program reports it, and that it says why it cannot be done where this computer cannot do it.
 *
 * What the rehearsal measures cannot be checked against a known time, so these tests check what can be known: how many steps were taken and timed, that the
 * times are positive and ordered, that the stopping rule of the plan is the rule that the plan states, and that the files and folders that a run would make
 * are not made. ResourceEstimateTest.cpp checks the words of the report.
 *
 * The rehearsals need a CUDA device and skip themselves without one; the refusals need none.
 */
#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "CfdSimulation.h"
#include "config/ConfigCommands.h"
#include "FileActions.h"
#include "resources/ResourceEstimate.h"
#include "config/SimulationConfig.h"
#include "resources/SpeedMeasurement.h"
#include "common/TextChecks.h"
#include "common/FileText.h"
#include "CfdTestCudaHelpers.cuh"
#include "common/TemporaryFolder.h"
#include "CommandResult.h"
#include "common/CapturedStreams.h"
#include "ConfigInFolder.h"

using namespace resource_estimate;

namespace {

using cfd_commands::CommandResult;
using cfd_commands::runFile;
using cfd_configs::askingForRuns;
using cfd_configs::configInFolder;
using cfd_configs::sayingToDo;
using cfdtest::RestoresTheCurrentGpu;
using test_files::TemporaryFolder;
using test_files::textOf;
using test_streams::CapturedStdout;
using test_text::contains;
using test_text::flat;

/// What the names of the folders that the tests of this file make start with.
constexpr const char* kFolderName = "cfd_check_settings_test_";

/**
 * @param precision `single` or `double`.
 * @param moreSections Further sections of the file, each beginning with a comma.
 * @return The text of a configuration file for six steps of a cavity of 4 by 5 by 6 intervals.
 */
std::string configText(const std::string& precision, const std::string& moreSections) {
    const std::string onDevice0 = R"({ "gpu_index_that_holds_and_solves_this_field": 0 })";
    return R"({
  "grid_length": { "x": 4, "y": 5, "z": 6 },
  "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
  "mesh": { "apply_tanh_clustering_towards_walls": false },
  "numerics": { "total_time": 5.5e-4, "stop_early_when_largest_residual_is_below": 0, "floating_point_precision": ")" + precision + R"(" },
  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
  "initial_conditions": { "initial_temperature_deviation_everywhere": 0.05, "initial_pressure_everywhere": 0.0 },
  "initial_velocity_everywhere": { "x": 0.02, "y": -0.03, "z": 0.04 },
  "gpu": { "temperature": )" + onDevice0 + R"(, "velocity": { "x": )" + onDevice0 + R"(, "y": )" + onDevice0 + R"(, "z": )" + onDevice0 +
           R"( }, "pressure": )" + onDevice0 + R"(, "electric_potential": )" + onDevice0 + R"( })" + moreSections + R"(
})";
}

/// @brief The sections that switch on everything that a step does besides the time scheme.
const char* const kEveryOptionalPartOfAStep =
    R"(, "time_averaging": { "accumulate_time_averages_and_fourier_modes": true, "fourier_angular_frequencies": [1.17114, 3.32] },
  "history_probe_extra_positions": { "x": [0.3, 0.6], "y": [0.3, 0.6], "z": [0.3, 0.6] },
  "diagnostics": { "print_conservation_checks_to_terminal": true, "conservation_check_every_this_many_time_steps": 2 })";

/**
 * @param folder Where the run of this configuration would write its files. A file cannot say where, so the test says it here.
 * @param precision `single` or `double`.
 * @param moreSections Further sections of the file, each beginning with a comma.
 * @return The configuration that `configText` describes, loaded the way main loads a file, with its output folder set.
 */
SimulationConfig configOf(const std::string& folder, const std::string& precision, const std::string& moreSections) {
    return configInFolder(folder, configText(precision, moreSections));
}

/// @return A simulation of the configuration in double precision, its starting flow set.
std::unique_ptr<CfdSimulation<double>> startedSimulation(const SimulationConfig& config) {
    auto simulation = std::make_unique<CfdSimulation<double>>(config);
    simulation->initialize();
    return simulation;
}

} // namespace

namespace {

class SpeedPlanTest : public RestoresTheCurrentGpu {};
class MeasureSpeedTest : public RestoresTheCurrentGpu {};
class CheckSettingsFileTest : public RestoresTheCurrentGpu {};

} // namespace

TEST_F(SpeedPlanTest, AFileThatSaysToCheckItsSettingsRehearsesThreeWarmUpStepsThenThreeToTwentyTimedStepsForUpToTenSeconds) {
    const SpeedPlan plan = speedTrialPlan();
    EXPECT_EQ(plan.warmUpSteps, 3);
    EXPECT_EQ(plan.fewestTimedSteps, 3);
    EXPECT_EQ(plan.mostTimedSteps, 20);
    EXPECT_DOUBLE_EQ(plan.secondsToSpend, 10.0);
}

TEST_F(SpeedPlanTest, TheUsageTextSaysWhichSettingOfTheFileAsksForTheRehearsal) {
    const std::string usage = config_schema::usageText();
    EXPECT_TRUE(contains(usage, "program.what_to_do_with_this_file")) << usage;
}

TEST_F(MeasureSpeedTest, TheRehearsalTakesTheWarmUpStepsAndTheFewestTimedStepsWhenNoTimeIsToBeSpent) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    const auto simulation = startedSimulation(configOf(folders.inside("out").string(), "double", ""));
    EXPECT_EQ(simulation->stepsTaken(), 0);
    const SpeedMeasurement measurement = simulation->timeSteps({2, 3, 10, 0.0});
    EXPECT_EQ(measurement.warmUpSteps, 2);
    EXPECT_EQ(measurement.timedSteps, 3) << "the budget of no seconds is spent at once, but three steps are timed whatever the budget";
    EXPECT_EQ(simulation->stepsTaken(), 5);
}

TEST_F(MeasureSpeedTest, TheRehearsalTakesAsManyTimedStepsAsAreAllowedWhileTheBudgetIsNotSpent) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    const auto simulation = startedSimulation(configOf(folders.inside("out").string(), "double", ""));
    const SpeedMeasurement measurement = simulation->timeSteps({1, 2, 5, 120.0});
    EXPECT_EQ(measurement.warmUpSteps, 1);
    EXPECT_EQ(measurement.timedSteps, 5) << "two minutes are not spent by five steps, so the most are taken";
    EXPECT_EQ(simulation->stepsTaken(), 6);
}

TEST_F(MeasureSpeedTest, TheRehearsalHasNoWarmUpWhenThePlanAsksForNone) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    const auto simulation = startedSimulation(configOf(folders.inside("out").string(), "double", ""));
    const SpeedMeasurement measurement = simulation->timeSteps({0, 1, 1, 0.0});
    EXPECT_EQ(measurement.warmUpSteps, 0);
    EXPECT_EQ(measurement.timedSteps, 1);
    EXPECT_EQ(simulation->stepsTaken(), 1);
    EXPECT_GT(measurement.secondsPerStep, 0.0);
}

TEST_F(MeasureSpeedTest, TheRehearsalStopsOnceTheBudgetIsSpentAndNotMoreThanOneStepLater) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    constexpr double kBudget = 0.02;
    const TemporaryFolder folders(kFolderName);
    const auto simulation = startedSimulation(configOf(folders.inside("out").string(), "double", ""));
    const SpeedMeasurement measurement = simulation->timeSteps({0, 2, 10000, kBudget});
    const double spent = measurement.secondsPerStep * measurement.timedSteps;
    EXPECT_GE(measurement.timedSteps, 2);
    EXPECT_LT(measurement.timedSteps, 10000) << "a rehearsal that spends 0.02 seconds on steps that take a millisecond or more does not take ten thousand of them";
    EXPECT_GE(spent, kBudget) << "it stopped before the budget was spent";
    if (measurement.timedSteps > 2) EXPECT_LT((measurement.timedSteps - 1) * measurement.fastestStepSeconds, kBudget) << "it went on after the budget was spent";
}

TEST_F(MeasureSpeedTest, TheTimesArePositiveAndTheMeanLiesBetweenTheFastestAndTheSlowestStep) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    const auto simulation = startedSimulation(configOf(folders.inside("out").string(), "double", ""));
    const SpeedMeasurement measurement = simulation->timeSteps({1, 4, 4, 0.0});
    EXPECT_GT(measurement.fastestStepSeconds, 0.0);
    EXPECT_LE(measurement.fastestStepSeconds, measurement.secondsPerStep);
    EXPECT_LE(measurement.secondsPerStep, measurement.slowestStepSeconds);
    EXPECT_EQ(measurement.setupSeconds, 0.0) << "timeSteps() leaves the setting up to its caller, who timed it";
}

TEST_F(MeasureSpeedTest, APlanMustAskForATimedStepAndNothingNegative) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    const auto simulation = startedSimulation(configOf(folders.inside("out").string(), "double", ""));
    EXPECT_THROW(simulation->timeSteps({-1, 1, 1, 0.0}), std::invalid_argument) << "a negative warm-up";
    EXPECT_THROW(simulation->timeSteps({0, 0, 1, 0.0}), std::invalid_argument) << "no timed step";
    EXPECT_THROW(simulation->timeSteps({0, 3, 2, 0.0}), std::invalid_argument) << "fewer at most than at least";
    EXPECT_THROW(simulation->timeSteps({0, 1, 1, -0.5}), std::invalid_argument) << "a negative budget";
    EXPECT_EQ(simulation->stepsTaken(), 0) << "a plan that is refused takes no step";
    EXPECT_NO_THROW(simulation->timeSteps({0, 1, 1, 0.0}));
}

TEST_F(MeasureSpeedTest, ARehearsalCreatesNoFolderAndWritesNoFileAndPrintsNothing) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    const std::filesystem::path outputFolder = folders.inside("never_made/not_even_this");
    const SimulationConfig config = configOf(outputFolder.string(), "double", kEveryOptionalPartOfAStep);
    CapturedStdout capture;
    const SpeedMeasurement measurement = measureSpeed(config, {1, 2, 4, 0.0});
    const std::string printed = capture.finish();
    EXPECT_FALSE(std::filesystem::exists(folders.inside("never_made")));
    EXPECT_EQ(printed, "") << "the conservation check, which a run prints, is not made in a rehearsal";
    EXPECT_EQ(measurement.timedSteps, 2);
    EXPECT_GT(measurement.setupSeconds, 0.0);
}

TEST_F(MeasureSpeedTest, ARehearsalLeavesTheFilesOfAnEarlierRunInItsFolderAsTheyWere) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    const std::filesystem::path outputFolder = folders.inside("earlier_run");
    const SimulationConfig config = configOf(outputFolder.string(), "double", "");
    {
        const CapturedStdout hidden;
        runSimulation(config);
    }
    std::map<std::string, std::string> before;
    for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(outputFolder)) before[entry.path().filename().string()] = textOf(entry.path());
    ASSERT_FALSE(before.empty());
    measureSpeed(config, {1, 2, 2, 0.0});
    std::map<std::string, std::string> after;
    for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(outputFolder)) after[entry.path().filename().string()] = textOf(entry.path());
    EXPECT_EQ(before, after) << "not a file added, removed or changed";
}

TEST_F(MeasureSpeedTest, ARehearsalOfARunThatResumesReadsItsRestartFileAndLeavesItAlone) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    const std::filesystem::path firstFolder = folders.inside("first");
    {
        const CapturedStdout hidden;
        runSimulation(configOf(firstFolder.string(), "double", ""));
    }
    const std::filesystem::path checkpoint = firstFolder / "checkpoint.cfdc";
    ASSERT_TRUE(std::filesystem::exists(checkpoint));
    const std::string before = textOf(checkpoint);
    const std::filesystem::path secondFolder = folders.inside("second");
    const SimulationConfig resuming = configOf(secondFolder.string(), "double", R"(, "restart": { "resume_from_this_restart_file": ")" + checkpoint.string() + R"(" })");
    const SpeedMeasurement measurement = measureSpeed(resuming, {1, 2, 2, 0.0});
    EXPECT_EQ(measurement.timedSteps, 2);
    EXPECT_EQ(textOf(checkpoint), before);
    EXPECT_FALSE(std::filesystem::exists(secondFolder));
}

TEST_F(MeasureSpeedTest, ARestartFileThatCannotBeReadFailsTheRehearsalAsItWouldFailTheRun) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    const SimulationConfig config = configOf(folders.inside("out").string(), "double",
                                             R"(, "restart": { "resume_from_this_restart_file": ")" + folders.inside("there_is_no_such_file.cfdc").string() + R"(" })");
    EXPECT_THROW(measureSpeed(config, {1, 2, 2, 0.0}), std::runtime_error);
}

TEST_F(MeasureSpeedTest, EveryPartOfAStepIsRehearsedInBothPrecisions) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    for (const char* precision : {"double", "single"}) {
        SCOPED_TRACE(precision);
        const SimulationConfig config = configOf(folders.inside(std::string("out_") + precision).string(), precision, kEveryOptionalPartOfAStep);
        CapturedStdout capture;
        const SpeedMeasurement measurement = measureSpeed(config, {1, 3, 3, 0.0});
        const std::string printed = capture.finish();
        EXPECT_EQ(measurement.timedSteps, 3);
        EXPECT_EQ(printed, "");
        EXPECT_GT(measurement.secondsPerStep, 0.0);
        EXPECT_GT(measurement.setupSeconds, 0.0);
        EXPECT_EQ(measurement.precision, std::string(precision) == "single" ? Precision::Single : Precision::Double) << "the steps are taken in the precision of the run";
    }
}

TEST_F(MeasureSpeedTest, EveryPartOfAStepIsRehearsedWhenTheRunIsSplitOverTwoGpus) {
    if (countGpus() < 2) GTEST_SKIP() << "fewer than two CUDA devices";
    const TemporaryFolder folders(kFolderName);
    std::string text = configText("double", kEveryOptionalPartOfAStep);
    const std::string onDevice0 = R"("z": { "gpu_index_that_holds_and_solves_this_field": 0 })";
    const std::string onDevice1 = R"("z": { "gpu_index_that_holds_and_solves_this_field": 1 })";
    ASSERT_NE(text.find(onDevice0), std::string::npos);
    text.replace(text.find(onDevice0), onDevice0.size(), onDevice1);
    SimulationConfig config = configInFolder(folders.inside("out").string(), text);
    const SpeedMeasurement measurement = measureSpeed(config, {1, 3, 3, 0.0});
    EXPECT_EQ(measurement.timedSteps, 3);
}

namespace {

/// @return `text`, a configuration, with program.what_to_do_with_this_file given as "check_settings".
std::string sayingToCheckTheSettings(const std::string& text) { return sayingToDo(text, "check_settings"); }

/// @brief Writes `text` to the file `path`.
void writeFile(const std::filesystem::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
}

} // namespace

TEST_F(CheckSettingsFileTest, AFileThatIsNotAcceptedIsAConfigurationErrorAndNothingIsTimed) {
    const TemporaryFolder folders(kFolderName);
    const std::filesystem::path file = folders.inside("bad.json");
    writeFile(file, sayingToCheckTheSettings(R"({ "grid_length": { "x": 4 } })"));
    const CommandResult result = runFile(file.string(), folders.inside("where_the_run_would_go"));
    EXPECT_EQ(result.status, 1);
    EXPECT_EQ(result.out, "");
    EXPECT_TRUE(contains(result.err, "Config error:")) << result.err;
}

/// A file that is accepted is told its settings and what the run needs, and then, on a computer with a GPU, how long the run takes from a rehearsal of a few steps; nothing is written.
TEST_F(CheckSettingsFileTest, AFileThatIsAcceptedIsToldWhatTheRunNeedsAndThenHowLongItTakes) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    const std::filesystem::path whereTheRunFolderWouldGo = folders.inside("never_made");
    const std::filesystem::path file = folders.inside("config.json");
    writeFile(file, sayingToCheckTheSettings(configText("double", "")));
    const CommandResult result = runFile(file.string(), whereTheRunFolderWouldGo);
    EXPECT_EQ(result.status, 0) << result.err;
    EXPECT_EQ(result.err, "");
    for (const std::string& part : std::vector<std::string>{"What this run will need, worked out from the settings alone (nothing was run):",
                             "Timing a few steps of " + file.string() + " on this computer. Nothing is written.",
                             "How long this run takes on this computer, from a rehearsal of a few steps (nothing was written):", "Setting up: ", "Stepping: ",
                             " a step in double precision, the mean of ", " steps timed after 3 warm-up steps", "The run: at most 6 steps, so about ",
                             "Not included, and added to this: writing the files",
                             "The simulation was not run: program.what_to_do_with_this_file is \"check_settings\" in this file. Set it to \"run\" to run it."})
        EXPECT_TRUE(contains(flat(result.out), flat(part))) << part << "\n" << result.out;
    EXPECT_LT(result.out.find("will need, worked out from the settings alone"), result.out.find("Timing a few steps of")) << "what it needs comes first, and then how long it takes";
    EXPECT_FALSE(contains(result.out, "Not timed")) << result.out;
    EXPECT_FALSE(std::filesystem::exists(whereTheRunFolderWouldGo)) << "a rehearsal makes no output_<i> folder, nor the folder that would hold it";
    std::printf("%s\n", result.out.c_str());
}

/// A file that asks for several runs is told how long all of them take, from the rehearsal of one, and still makes no folder.
TEST_F(CheckSettingsFileTest, AFileThatAsksForSeveralRunsIsToldHowLongAllOfThemTake) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    const std::filesystem::path whereTheRunFolderWouldGo = folders.inside("never_made");
    const std::filesystem::path file = folders.inside("config.json");
    writeFile(file, askingForRuns(sayingToCheckTheSettings(configText("double", "")), 3));
    const CommandResult result = runFile(file.string(), whereTheRunFolderWouldGo);
    EXPECT_EQ(result.status, 0) << result.err;
    EXPECT_TRUE(contains(flat(result.out), "The file asks for 3 runs, one after the other (program.what_to_do_with_this_file), so about ")) << result.out;
    EXPECT_FALSE(std::filesystem::exists(whereTheRunFolderWouldGo)) << "a rehearsal makes no folder, however many runs the file asks for";
}

TEST_F(CheckSettingsFileTest, ARehearsalThatFailsIsASimulationErrorAndTheReportIsNotPrinted) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    const std::filesystem::path file = folders.inside("config.json");
    writeFile(file, sayingToCheckTheSettings(configText("double",
                               R"(, "restart": { "resume_from_this_restart_file": ")" + folders.inside("there_is_no_such_file.cfdc").string() + R"(" })")));
    const CommandResult result = runFile(file.string(), folders.inside("out"));
    EXPECT_EQ(result.status, 2);
    EXPECT_TRUE(contains(result.err, "Simulation error:")) << result.err;
    EXPECT_FALSE(contains(result.out, "How long this run takes")) << result.out;
    EXPECT_TRUE(contains(result.out, "Timing a few steps of ")) << "it said what it was about to do";
}

/// A GPU that this computer lacks does not make the file wrong, since it is right for the computer that has it: the file is told what the run needs and why it cannot be timed here, and the
/// reason names the GPU and the fields on it.
TEST_F(CheckSettingsFileTest, AGpuThatThisComputerLacksIsReportedAsWhyTheRunCannotBeTimedAndIsNoError) {
    const TemporaryFolder folders(kFolderName);
    std::string text = configText("double", "");
    const std::string onDevice0 = R"("pressure": { "gpu_index_that_holds_and_solves_this_field": 0 })";
    const std::string onDevice99 = R"("pressure": { "gpu_index_that_holds_and_solves_this_field": 99 })";
    ASSERT_NE(text.find(onDevice0), std::string::npos);
    text.replace(text.find(onDevice0), onDevice0.size(), onDevice99);
    const std::filesystem::path file = folders.inside("config.json");
    writeFile(file, sayingToCheckTheSettings(text));
    const CommandResult result = runFile(file.string(), folders.inside("out"));
    EXPECT_EQ(result.status, 0) << result.err;
    EXPECT_EQ(result.err, "");
    const int count = countGpus();
    const std::string has = count == 0 ? "no CUDA GPU" : count == 1 ? "1 GPU, numbered 0" : std::to_string(count) + " GPUs, numbered 0 to " + std::to_string(count - 1);
    EXPECT_TRUE(contains(flat(result.out), flat("Not timed: this computer cannot take a few steps of this file as it stands. The configuration puts fields on GPU 99 (gpu.pressure), and this computer has " +
                                                  has + ". Set gpu_index_that_holds_and_solves_this_field in each of those gpu sections to a GPU that this computer has."))) << result.out;
    EXPECT_TRUE(contains(result.out, "What this run will need, worked out from the settings alone")) << "the settings are still checked and what the run needs is still said";
    EXPECT_FALSE(contains(result.out, "Timing a few steps of ")) << "nothing was tried";
    EXPECT_FALSE(contains(result.out, "How long this run takes")) << "nothing was timed, so there is no report";
    EXPECT_TRUE(contains(flat(result.out), "The simulation was not run: program.what_to_do_with_this_file is \"check_settings\" in this file.")) << result.out;
    EXPECT_FALSE(std::filesystem::exists(folders.inside("out"))) << "no folder is made";
}

/// A grid that no GPU holds, 2000 intervals each way, which needs about a terabyte, is told that it cannot be timed, with how much the GPU has free and how much the run needs on it, and
/// nothing is tried on the GPU. The copy of Conv.ddd is off, since the loader refuses it for a grid whose arrays one Fortran record cannot hold.
TEST_F(CheckSettingsFileTest, AGridThatTheGpuCannotHoldIsReportedAsWhyTheRunCannotBeTimed) {
    if (countGpus() < 1) GTEST_SKIP() << "no CUDA device";
    const TemporaryFolder folders(kFolderName);
    std::string text = configText("double", R"(, "restart": { "also_write_the_original_fortran_conv_ddd_beside_each_checkpoint": false })");
    text.replace(text.find(R"("x": 4, "y": 5, "z": 6)"), std::string(R"("x": 4, "y": 5, "z": 6)").size(), R"("x": 2000, "y": 2000, "z": 2000)");
    const std::filesystem::path file = folders.inside("config.json");
    writeFile(file, sayingToCheckTheSettings(text));
    const CommandResult result = runFile(file.string(), folders.inside("out"));
    EXPECT_EQ(result.status, 0) << result.err;
    EXPECT_TRUE(contains(flat(result.out), "Not timed: this computer cannot take a few steps of this file as it stands. This computer's GPU 0 has ")) << result.out;
    EXPECT_TRUE(contains(flat(result.out), "free, and the run needs ")) << result.out;
    EXPECT_TRUE(contains(flat(result.out), "To make it fit: use a coarser grid")) << result.out;
    EXPECT_FALSE(contains(result.out, "Timing a few steps of ")) << "nothing was tried";
}
