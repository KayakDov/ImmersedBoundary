/**
 * @file CfdSimulationStartUpTest.cu
 * @brief GoogleTest verification of the start-up of a fresh run (numerics.start_up_time_step_size and numerics.start_up_total_time), and of the stop of a run at a flow that is not finite.
 *
 * A run with a start-up is a run of the start-up, in the folder start_up of the run's folder, and then a run that resumes from the checkpoint that the start-up leaves. The tests make
 * the same two runs by hand, one of the start-up's time at its time step and one that resumes from the checkpoint of the first at the run's time step, and a run with the start-up
 * must end in the checkpoint of the second, clock included, and leave the checkpoint of the first in start_up. They do this in both precisions, since the two runs are made in the precision of
 * the run and hand the flow over in a file of it.
 *
 * A flow that is not finite is made by resuming from a checkpoint with a NaN in it. The run must stop at the first report that finds it, after printing the row that shows it, and say
 * where, and how a time step that suits the flow can be had.
 */
#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include <filesystem>
#include <string>
#include <utility>

#include "CfdSimulation.h"
#include "common/CapturedStreams.h"
#include "common/TemporaryFolder.h"
#include "common/TextChecks.h"
#include "common/ThrownErrors.h"
#include "config/SimulationConfig.h"
#include "fields/StaggeredGrid.h"
#include "setup/CheckpointIO.h"
#include "BlownUpFlow.h"
#include "FinishedRun.h"
#include "SameRun.h"
#include "SmallCavity.h"

namespace {

using cfd_blown_up::resumingFromANaN;
using cfd_runs::FinishedRun;
using cfd_runs::capturedRun;
using test_errors::runtimeErrorOf;
using test_files::TemporaryFolder;
using test_streams::printedBy;
using test_text::contains;

constexpr const char* kFolderName = "cfd_start_up_test_"; ///< What the names of the folders that the tests of this file make start with.
constexpr double kRunTimeStep = 1e-4;                      ///< The time step of the run.
constexpr double kStartUpTimeStep = 5e-5;                  ///< The time step of the start-up, which is smaller.
constexpr int kRunSteps = 3;                               ///< The steps that the run takes.
constexpr int kStartUpSteps = 4;                           ///< The steps that the start-up takes.
constexpr double kRunTime = (kRunSteps - 0.5) * kRunTimeStep;                ///< The time of the run: half a step short of its last step, so that the number of steps is not a matter of rounding.
constexpr double kStartUpTime = (kStartUpSteps - 0.5) * kStartUpTimeStep;    ///< The time of the start-up, in the same way.
constexpr double kTimeAfterBoth = kStartUpSteps * kStartUpTimeStep + kRunSteps * kRunTimeStep; ///< What the clock reads after the start-up and the run.

/// @return The small cavity in numbers of `precision` that writes into `folder`, never stops early and reports every step.
SimulationConfig cavityIn(const std::filesystem::path& folder, Precision precision) {
    SimulationConfig config = cfdtest::smallCavity(10.0);
    config.precision = precision;
    config.epsConvergence = 0.0;
    config.printEvery = 1;
    config.outputDirectory = folder.string();
    return config;
}

/// @return `config` as a run of `duration` at `timeStep`.
SimulationConfig lasting(SimulationConfig config, double duration, double timeStep) {
    config.runDuration = duration;
    config.timeStep = timeStep;
    return config;
}

/// @return The run that takes the start-up alone, made by hand: the cavity at the time step of the start-up for its time.
SimulationConfig theStartUpByHand(const std::filesystem::path& folder, Precision precision) {
    return lasting(cavityIn(folder, precision), kStartUpTime, kStartUpTimeStep);
}

/// @return The run that follows the start-up, made by hand: the cavity at the time step of the run for its time, resuming from `checkpoint`, which keeps the clock of the file.
SimulationConfig theRunAfterItByHand(const std::filesystem::path& folder, Precision precision, const std::filesystem::path& checkpoint) {
    SimulationConfig config = lasting(cavityIn(folder, precision), kRunTime, kRunTimeStep);
    config.restartFile = checkpoint.string();
    return config;
}

/// @return The run with a start-up, as a file asks for it: the cavity at the time step of the run for its time, with the start-up's settings.
SimulationConfig withTheStartUp(const std::filesystem::path& folder, Precision precision) {
    SimulationConfig config = lasting(cavityIn(folder, precision), kRunTime, kRunTimeStep);
    config.startUpTimeStep = kStartUpTimeStep;
    config.startUpDuration = kStartUpTime;
    return config;
}

/// @return What the run `config` printed and left in its folder.
FinishedRun runOf(const SimulationConfig& config) {
    return capturedRun(config.outputDirectory, [&] { runSimulation(config); });
}

/// @brief The runs that a test compares: the two made by hand and the one with the start-up.
struct TheRuns {
    FinishedRun startUpByHand;  ///< The run of the start-up alone.
    FinishedRun afterItByHand;  ///< The run that resumes from its checkpoint.
    FinishedRun withStartUp;    ///< The run that takes the start-up itself.
    SimulationConfig config;    ///< The configuration of the run with the start-up.
};

/// @return The three runs, each in a folder of its own inside `folders`, in numbers of `precision`.
TheRuns makeTheRuns(const TemporaryFolder& folders, Precision precision) {
    TheRuns made;
    made.startUpByHand = runOf(theStartUpByHand(folders.inside("start_up_by_hand"), precision));
    made.afterItByHand = runOf(theRunAfterItByHand(folders.inside("after_it_by_hand"), precision, made.startUpByHand.checkpoint()));
    made.config = withTheStartUp(folders.inside("with_start_up"), precision);
    made.withStartUp = runOf(made.config);
    return made;
}

/// @return The clock that the checkpoint of `run` holds, which was written in numbers of type `Real`.
template<typename Real>
double clockOf(const FinishedRun& run, const SimulationConfig& config) {
    return CheckpointIO::readData<Real>(run.checkpoint().string(), StaggeredGrid(config)).elapsedTime;
}

/// @return What the folder start_up of the run `run` left, which `capturedRun` reads like the folder of any run.
FinishedRun startUpOf(const FinishedRun& run) { return capturedRun(run.folder / "start_up", [] {}); }

/// Expects a run that takes a start-up to end in the checkpoint of the run that resumes from the start-up made by hand, and to leave the checkpoint of the start-up in start_up, to `tolerance`.
template<typename Real>
void expectTheStartUpIsTheTwoRunsByHand(Precision precision, double tolerance) {
    const TemporaryFolder folders(kFolderName);
    const TheRuns runs = makeTheRuns(folders, precision);
    const StaggeredGrid grid(runs.config);
    cfd_runs::expectTheSameCheckpoint<Real>(runs.withStartUp, runs.afterItByHand, grid, tolerance);
    cfd_runs::expectTheSameCheckpoint<Real>(startUpOf(runs.withStartUp), runs.startUpByHand, grid, tolerance);
}

/// @return What the error that stops the run of `config` says, or nothing if no error stops it, and what the run printed.
std::pair<std::string, std::string> saidAndPrintedBy(const SimulationConfig& config) {
    std::string said;
    const std::string printed = printedBy([&] { said = runtimeErrorOf([&] { runSimulation(config); }); });
    return {said, printed};
}

/// @return The small cavity in double precision, which resumes from a checkpoint with a NaN in it that is written in `folders`, and reports every `reportEvery` steps for `steps` steps of the run's time step.
SimulationConfig blownUp(const TemporaryFolder& folders, int reportEvery, int steps) {
    SimulationConfig config = lasting(cavityIn(folders.inside("run"), Precision::Double), (steps - 0.5) * kRunTimeStep, kRunTimeStep);
    config.printEvery = reportEvery;
    return resumingFromANaN(config, folders.inside("nan.cfdc"));
}

} // namespace

TEST(StartUpRunTest, ARunInDoublePrecisionThatTakesAStartUpEndsWhereTheTwoRunsMadeByHandEnd) {
    expectTheStartUpIsTheTwoRunsByHand<double>(Precision::Double, 1e-10);
}

TEST(StartUpRunTest, ARunInSinglePrecisionThatTakesAStartUpEndsWhereTheTwoRunsMadeByHandEnd) {
    expectTheStartUpIsTheTwoRunsByHand<float>(Precision::Single, 1e-5);
}

TEST(StartUpRunTest, TheClockRunsOnFromTheStartUpIntoTheRun) {
    const TemporaryFolder folders(kFolderName);
    const TheRuns runs = makeTheRuns(folders, Precision::Double);
    EXPECT_NEAR(clockOf<double>(startUpOf(runs.withStartUp), runs.config), kStartUpSteps * kStartUpTimeStep, 1e-12);
    EXPECT_NEAR(clockOf<double>(runs.withStartUp, runs.config), kTimeAfterBoth, 1e-12);
}

TEST(StartUpRunTest, AStartUpLeavesItsFilesInTheFolderStartUpAndARunWithoutOneLeavesNoSuchFolder) {
    const TemporaryFolder folders(kFolderName);
    const TheRuns runs = makeTheRuns(folders, Precision::Double);
    EXPECT_TRUE(runs.withStartUp.left("start_up/checkpoint.cfdc"));
    EXPECT_TRUE(runs.withStartUp.left("checkpoint.cfdc"));
    EXPECT_FALSE(runs.afterItByHand.left("start_up"));
    EXPECT_FALSE(runs.startUpByHand.left("start_up"));
}

TEST(StartUpRunTest, TheStepsOfTheStartUpAreInTheSerieOfTheStartUpAndTheStepsOfTheRunInTheSerieOfTheRun) {
    const TemporaryFolder folders(kFolderName);
    const TheRuns runs = makeTheRuns(folders, Precision::Double);
    EXPECT_EQ(cfd_runs::serieOf(runs.withStartUp).size(), static_cast<size_t>(kRunSteps));
    EXPECT_EQ(cfd_runs::serieOf(startUpOf(runs.withStartUp)).size(), static_cast<size_t>(kStartUpSteps));
}

TEST(NotFiniteFlowTest, ARunStopsAtTheFirstReportThatFindsTheFlowNotFiniteAndSaysWhere) {
    const TemporaryFolder folders(kFolderName);
    const auto [said, printed] = saidAndPrintedBy(blownUp(folders, 3, 6));
    EXPECT_TRUE(contains(said, "The flow is not finite")) << said;
    EXPECT_TRUE(contains(said, "at step 3 of this run")) << said;
    EXPECT_TRUE(contains(said, "Time=")) << said;
    EXPECT_TRUE(contains(printed, "Istp=     3")) << "the row that shows the flow is not finite is printed before the run stops: " << printed;
    EXPECT_FALSE(contains(printed, "Istp=     6")) << printed;
}

TEST(NotFiniteFlowTest, TheMessageNamesTheSettingsThatTakeTheFirstStepsAtASmallerTimeStep) {
    const TemporaryFolder folders(kFolderName);
    const std::string said = saidAndPrintedBy(blownUp(folders, 1, 2)).first;
    EXPECT_TRUE(contains(said, "numerics.start_up_time_step_size")) << said;
    EXPECT_TRUE(contains(said, "numerics.start_up_total_time")) << said;
}

TEST(NotFiniteFlowTest, ARunThatReportsEveryStepStopsAtTheFirst) {
    const TemporaryFolder folders(kFolderName);
    const std::string said = saidAndPrintedBy(blownUp(folders, 1, 6)).first;
    EXPECT_TRUE(contains(said, "at step 1 of this run")) << said;
}

TEST(NotFiniteFlowTest, ARunWhoseFlowStaysFiniteIsNotStopped) {
    const TemporaryFolder folders(kFolderName);
    const SimulationConfig config = lasting(cavityIn(folders.inside("run"), Precision::Double), kRunTime, kRunTimeStep);
    EXPECT_EQ(saidAndPrintedBy(config).first, "");
}
