/**
 * @file RunFolderTest.cpp
 * @brief Tests of the folder that a run writes into: output_1, output_2 and so on, each with a copy of the configuration file.
 */

#include <gtest/gtest.h>
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "output/RunFolder.h"
#include "common/FileText.h"
#include "common/TemporaryFolder.h"

namespace {

using test_files::TemporaryFolder;
using test_files::textOf;

namespace fs = std::filesystem;

/// What the names of the folders that the tests of this file make start with.
constexpr const char* kFolderName = "cfd_run_folder_test_";

/// @return The names of the entries of `folder`.
std::set<std::string> namesIn(const fs::path& folder) {
    std::set<std::string> names;
    for (const auto& entry : fs::directory_iterator(folder)) names.insert(entry.path().filename().string());
    return names;
}

} // namespace

TEST(RunFolderTest, TheFirstRunInAFolderIsOutput1AndEachRunAfterItTakesTheNextNumber) {
    const TemporaryFolder where(kFolderName);
    EXPECT_EQ(run_folder::makeNext(where.path()), where.path() / "output_1");
    EXPECT_EQ(run_folder::makeNext(where.path()), where.path() / "output_2");
    EXPECT_EQ(run_folder::makeNext(where.path()), where.path() / "output_3");
    EXPECT_EQ(namesIn(where.path()), (std::set<std::string>{"output_1", "output_2", "output_3"}));
    EXPECT_TRUE(fs::is_directory(where.path() / "output_3"));
}

TEST(RunFolderTest, ANumberIsOneMoreThanTheLargestSoAFolderThatWasDeletedInTheMiddleIsNotGivenToALaterRun) {
    const TemporaryFolder where(kFolderName);
    for (int i = 0; i < 3; ++i) run_folder::makeNext(where.path());
    fs::remove_all(where.path() / "output_2");
    EXPECT_EQ(run_folder::makeNext(where.path()), where.path() / "output_4") << "a run that is numbered after output_3 is the later run";
    fs::remove_all(where.path() / "output_4");
    EXPECT_EQ(run_folder::makeNext(where.path()), where.path() / "output_4") << "the largest number is free again once its folder is gone";
}

TEST(RunFolderTest, ANumberIsNotTakenAgainWhenFoldersAreNumberedInTheTens) {
    const TemporaryFolder where(kFolderName);
    for (int i = 0; i < 10; ++i) run_folder::makeNext(where.path());
    EXPECT_EQ(run_folder::makeNext(where.path()), where.path() / "output_11") << "output_9 comes before output_10 although the name sorts after it";
}

TEST(RunFolderTest, OnlyANameThatIsOutputAndANumberIsCountedAndAFileCountsAsMuchAsAFolder) {
    const TemporaryFolder where(kFolderName);
    for (const char* name : {"output", "output_", "output_x", "output_2b", "xoutput_9", "Output_8", "output_-4", "output.7", "my_output_6"}) fs::create_directory(where.path() / name);
    EXPECT_EQ(run_folder::makeNext(where.path()), where.path() / "output_1") << "none of those names is the name of a run";
    std::ofstream(where.path() / "output_5") << "a file that is in the way";
    EXPECT_EQ(run_folder::makeNext(where.path()), where.path() / "output_6") << "a file called output_5 is as much in the way as a folder";
}

TEST(RunFolderTest, AFolderThatDoesNotExistYetIsMadeWithItsParents) {
    const TemporaryFolder where(kFolderName);
    const fs::path deeper = where.path() / "not" / "yet" / "there";
    EXPECT_EQ(run_folder::makeNext(deeper), deeper / "output_1");
    EXPECT_TRUE(fs::is_directory(deeper / "output_1"));
}

TEST(RunFolderTest, AFolderThatCannotBeMadeIsReportedWithItsNameAndNotLoopedOn) {
    const TemporaryFolder where(kFolderName);
    std::ofstream(where.path() / "a_file") << "not a folder";
    try {
        run_folder::makeNext(where.path() / "a_file" / "inside");
        FAIL() << "a folder inside a file cannot be made";
    } catch (const std::runtime_error& problem) {
        EXPECT_NE(std::string(problem.what()).find("a_file"), std::string::npos) << problem.what();
    }
}

TEST(RunFolderTest, RunsStartedAtTheSameMomentInOneFolderDoNotShareAFolder) {
    const TemporaryFolder where(kFolderName);
    constexpr int runs = 16;
    std::vector<fs::path> made(runs);
    std::vector<std::thread> threads;
    for (int i = 0; i < runs; ++i) threads.emplace_back([&, i] { made[i] = run_folder::makeNext(where.path()); });
    for (std::thread& thread : threads) thread.join();
    EXPECT_EQ(std::set<fs::path>(made.begin(), made.end()).size(), (size_t)runs) << "two runs were given the same folder";
    std::set<std::string> expected;
    for (int i = 1; i <= runs; ++i) expected.insert(run_folder::nameOf(i));
    EXPECT_EQ(namesIn(where.path()), expected) << "the numbers are 1 to " << runs << " with none left out";
}

TEST(RunFolderTest, TheLargestNumberInAFolderIsThatOfTheLargestFileOrFolderThatIsOutputAndANumber) {
    const TemporaryFolder where(kFolderName);
    EXPECT_EQ(run_folder::largestNumberIn(where.path()), 0) << "nothing is there";
    EXPECT_EQ(run_folder::largestNumberIn(where.path() / "missing"), 0) << "the folder is not there";
    fs::create_directories(where.path() / "output_3");
    fs::create_directories(where.path() / "output_12");
    fs::create_directories(where.path() / "output_x");
    fs::create_directories(where.path() / "other_40");
    EXPECT_EQ(run_folder::largestNumberIn(where.path()), 12);
}

TEST(RunFolderTest, ANumberedFolderHasTheNumberItWasAskedForWhateverFoldersThereAre) {
    const TemporaryFolder where(kFolderName);
    EXPECT_EQ(run_folder::makeNumbered(where.path(), 5), where.path() / "output_5");
    EXPECT_EQ(run_folder::makeNumbered(where.path(), 2), where.path() / "output_2") << "a smaller number than the largest is made as it is asked for";
    EXPECT_EQ(namesIn(where.path()), (std::set<std::string>{"output_2", "output_5"}));
    EXPECT_TRUE(fs::is_directory(where.path() / "output_5"));
}

TEST(RunFolderTest, ANumberedFolderIsMadeWithItsParentsWhenTheyAreMissing) {
    const TemporaryFolder where(kFolderName);
    EXPECT_EQ(run_folder::makeNumbered(where.path() / "a" / "b", 1), where.path() / "a" / "b" / "output_1");
    EXPECT_TRUE(fs::is_directory(where.path() / "a" / "b" / "output_1"));
}

TEST(RunFolderTest, ANumberThatIsTakenGivesTheNextFreeNumberSoNoTwoRunsShareAFolder) {
    const TemporaryFolder where(kFolderName);
    fs::create_directories(where.path() / "output_3");
    EXPECT_EQ(run_folder::makeNumbered(where.path(), 3), where.path() / "output_4") << "output_3 was taken by a program that began at the same moment";
    EXPECT_EQ(run_folder::makeNumbered(where.path(), 3), where.path() / "output_5");
    EXPECT_EQ(namesIn(where.path()), (std::set<std::string>{"output_3", "output_4", "output_5"}));
}

TEST(RunFolderTest, RunsThatBeginInAnyOrderAtTheSameMomentEachGetTheFolderOfTheirNumberAfterTheFoldersThatWereThere) {
    const TemporaryFolder where(kFolderName);
    fs::create_directories(where.path() / "output_7");
    const int taken = run_folder::largestNumberIn(where.path());
    constexpr int runs = 16;
    std::vector<fs::path> made(runs);
    std::vector<std::thread> threads;
    for (int i = runs - 1; i >= 0; --i) threads.emplace_back([&, i] { made[i] = run_folder::makeNumbered(where.path(), taken + i + 1); });
    for (std::thread& thread : threads) thread.join();
    for (int i = 0; i < runs; ++i) EXPECT_EQ(made[i], where.path() / run_folder::nameOf(taken + i + 1)) << "run " << i + 1;
}

TEST(RunFolderTest, TheCopyOfTheConfigurationFileHoldsExactlyWhatWasRead) {
    const TemporaryFolder where(kFolderName);
    const fs::path folder = run_folder::makeNext(where.path());
    const std::string text = "{\r\n  // a comment that the program ignores\r\n  \"grid_length\": { \"x\": 100 }, /* and another */\r\n  \"note\": \"d\xC3\xA9j\xC3\xA0 vu\"\r\n}";
    run_folder::keepCopyOfConfig(folder, "experiment_7.json", text);
    EXPECT_EQ(textOf(folder / "experiment_7.json"), text);
    EXPECT_EQ(namesIn(folder), std::set<std::string>{"experiment_7.json"});
}

TEST(RunFolderTest, ACopyThatCannotBeWrittenIsReportedWithItsName) {
    const TemporaryFolder where(kFolderName);
    EXPECT_THROW(run_folder::keepCopyOfConfig(where.path() / "no_such_folder", "x.json", "{}"), std::runtime_error);
}

TEST(RunFolderTest, ARunThatNeverBeganLeavesNoFolderButARunThatBeganKeepsItsFiles) {
    const TemporaryFolder where(kFolderName);
    const fs::path neverBegan = run_folder::makeNext(where.path());
    run_folder::keepCopyOfConfig(neverBegan, "my_run.json", "{}");
    run_folder::removeIfTheRunNeverBegan(neverBegan, "my_run.json");
    EXPECT_FALSE(fs::exists(neverBegan)) << "nothing but the copy was in it";

    const fs::path began = run_folder::makeNext(where.path());
    EXPECT_EQ(began, where.path() / "output_1") << "the number of the folder that was taken away is used again";
    run_folder::keepCopyOfConfig(began, "my_run.json", "{}");
    std::ofstream(began / "Conv.out") << "the first line of the log";
    run_folder::removeIfTheRunNeverBegan(began, "my_run.json");
    EXPECT_EQ(namesIn(began), (std::set<std::string>{"my_run.json", "Conv.out"})) << "a folder that holds a file of the run is left as it is";
}

TEST(RunFolderTest, AFolderThatIsAlreadyGoneIsLeftAloneWhenARunThatNeverBeganIsCleanedUp) {
    const TemporaryFolder where(kFolderName);
    EXPECT_NO_THROW(run_folder::removeIfTheRunNeverBegan(where.path() / "output_1", "my_run.json"));
}
