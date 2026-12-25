/**
 * @file RunWordsTest.cpp
 * @brief GoogleTest verification, without a GPU, of the words that name one of the runs of a file and say how many runs the file asks for and how they go: for runs one after the other, for
 * runs at the same time on several GPUs, and for the points of ranges. Nothing here needs a GPU.
 */
#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "RangedConfigs.h"
#include "config/SimulationConfig.h"
#include "runs/RunWords.h"
#include "runs/SeveralRuns.h"

namespace {

/**
 * @param runsAtEachPoint The number of runs in program.what_to_do_with_this_file.
 * @param gpus program.use_gpus; empty for runs one after the other.
 * @param points How many numbers each of the two ranges of the physics has, so that the file has the square of it as its points; 0 for a file with no range.
 * @return The configuration of such a file.
 */
SimulationConfig fileOf(int runsAtEachPoint, const std::vector<int>& gpus, int points) {
    SimulationConfig config;
    config.numberOfRuns = runsAtEachPoint;
    if (!gpus.empty()) config.gpuOfEachRunAtTheSameTime = gpus;
    return points > 0 ? cfd_configs::loopedOverRanges(config, points, points) : config;
}

/// @return The words that say what the configuration of `fileOf(runsAtEachPoint, gpus, points)` asks for.
std::string describedFile(int runsAtEachPoint, const std::vector<int>& gpus, int points) { return run_words::describe(run_words::askedBy(fileOf(runsAtEachPoint, gpus, points))); }

/// @return The name of run `runNumber` of `fileOf(runsAtEachPoint, gpus, points)`.
std::string nameOfRun(int runsAtEachPoint, int points, int runNumber) { return run_words::nameOf(several_runs::configOfRun(fileOf(runsAtEachPoint, {}, points), runNumber)); }

} // namespace

TEST(RunWordsTest, WhatAFileAsksForIsHowManyRunsHowManyPointsHowManyRunsAtEachAndTheGpus) {
    const run_words::RunsAsked asked = run_words::askedBy(fileOf(5, {0, 1}, 3));
    EXPECT_EQ(asked.runs, 45u);
    EXPECT_EQ(asked.points, 9u);
    EXPECT_EQ(asked.runsAtEachPoint, 5);
    EXPECT_EQ(asked.gpus, (std::vector<int>{0, 1}));
    EXPECT_TRUE(run_words::askedBy(fileOf(1, {}, 0)).gpus.empty());
    EXPECT_EQ(run_words::askedBy(fileOf(1, {}, 0)).points, 1u);
}

TEST(RunWordsTest, RunsOneAfterTheOtherAreDescribedBySettingProgramWhatToDoWithThisFileAlone) {
    EXPECT_EQ(describedFile(10, {}, 0), "10 runs, one after the other (program.what_to_do_with_this_file)");
    EXPECT_EQ(describedFile(1, {}, 0), "1 run, one after the other (program.what_to_do_with_this_file)");
}

TEST(RunWordsTest, RunsAtTheSameTimeSayHowManyAtATimeAndOnWhichGpusAndNameBothSettings) {
    EXPECT_EQ(describedFile(3, {0, 1}, 0), "3 runs, 2 at a time, on GPUs 0 and 1 (program.what_to_do_with_this_file and program.use_gpus)");
    EXPECT_EQ(describedFile(3, {0, 0, 1}, 0), "3 runs, 3 at a time, on GPUs 0, 0 and 1 (program.what_to_do_with_this_file and program.use_gpus)");
}

TEST(RunWordsTest, OneListedGpuMeansOneRunAtATimeOnThatGpu) {
    EXPECT_EQ(describedFile(3, {1}, 0), "3 runs, one after the other, each on GPU 1 (program.what_to_do_with_this_file and program.use_gpus)");
}

TEST(RunWordsTest, RunsAtThePointsOfRangesSayHowTheyAreDividedBetweenThePoints) {
    EXPECT_EQ(describedFile(5, {}, 3), "45 runs, 5 at each of the 9 points of the ranges, one after the other (program.what_to_do_with_this_file)");
    EXPECT_EQ(describedFile(1, {}, 2), "4 runs, one at each of the 4 points of the ranges, one after the other (program.what_to_do_with_this_file)");
    EXPECT_EQ(describedFile(2, {0, 1}, 2), "8 runs, 2 at each of the 4 points of the ranges, 2 at a time, on GPUs 0 and 1 (program.what_to_do_with_this_file and program.use_gpus)");
}

TEST(RunWordsTest, ARangeOfOneNumberIsOnePointAndNeedsNoWordsAboutPoints) {
    EXPECT_EQ(describedFile(3, {}, 1), "3 runs, one after the other (program.what_to_do_with_this_file)");
}

TEST(RunWordsTest, ARunOfAFileWithoutRangesIsNamedByItsNumberAndTheirCount) {
    EXPECT_EQ(nameOfRun(10, 0, 3), "run 3 of 10");
}

TEST(RunWordsTest, ARunOfAFileWithOneRunAtEachPointIsNamedByItsNumberAlone) {
    EXPECT_EQ(nameOfRun(1, 2, 4), "run 4 of 4");
}

TEST(RunWordsTest, ARunOfAFileWithSeveralRunsAtEachPointIsNamedByItsPointAndItsStart) {
    EXPECT_EQ(nameOfRun(5, 2, 7), "run 7 of 20 (point 2 of 4, start 2 of 5)");
    EXPECT_EQ(nameOfRun(5, 2, 1), "run 1 of 20 (point 1 of 4, start 1 of 5)");
    EXPECT_EQ(nameOfRun(5, 2, 20), "run 20 of 20 (point 4 of 4, start 5 of 5)");
}
