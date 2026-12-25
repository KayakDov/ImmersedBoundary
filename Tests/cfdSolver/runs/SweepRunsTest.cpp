/**
 * @file SweepRunsTest.cpp
 * @brief GoogleTest verification, without a GPU, of the runs that a file with ranges makes: how they are numbered across the points, which constants, start and seed each has, what Conv.out
 * and the terminal say of it, how the runs are listed with their folders, and the loops that make them, one after the other and at the same time on several GPUs.
 *
 * The notation of a range is tested in ValueRangeTest.cpp, how a file gives one in RangeSettingsTest.cpp, and a file that makes several runs from one point in SeveralRunsTest.cpp.
 * Nothing here needs a GPU: the loop at the same time is given tasks that touch no GPU.
 */
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "RangedConfigs.h"
#include "common/TextChecks.h"
#include "common/ThrownErrors.h"
#include "config/SimulationConfig.h"
#include "config/SimulationConfigSchema.h"
#include "config/ValueRange.h"
#include "runs/SeveralRuns.h"
#include "setup/StartingFields.h"

namespace {

using test_errors::invalidArgumentOf;
using test_errors::runtimeErrorOf;
using test_text::contains;

constexpr int kStarts = 2;      ///< The runs at each point of the file of these tests.
constexpr int kPoints = 6;      ///< Grashof has 2 numbers and Hartmann has 3.
constexpr int kTotalRuns = 12;  ///< kPoints x kStarts.

/// @return The configuration of a file that loops grashof over 1000 and 2000 and hartmann over 100, 200 and 300, and makes `starts` runs at each point; they start the pressure at random from the
/// seed 100 if `random`, and from a number if not.
SimulationConfig fileOf(int starts, bool random) {
    SimulationConfig config;
    config.numberOfRuns = starts;
    return cfd_configs::loopedOverRanges(random ? cfd_configs::withRandomPressure(config, 100) : config, 2, 3);
}

/// @return The configuration of the usual file of these tests, which starts the pressure at random and makes kStarts runs at each of its kPoints points.
SimulationConfig usualFile() { return fileOf(kStarts, true); }

/// @return The folders output_1 to output_`count`.
std::vector<std::filesystem::path> foldersOfTheFirst(int count) {
    std::vector<std::filesystem::path> folders;
    for (int run = 1; run <= count; ++run) folders.push_back("output_" + std::to_string(run));
    return folders;
}

/// @return What a run that carries out `config` is: its number, point, start and seed, and its constants.
struct RunSeen {
    size_t number = 0;
    int point = 0;
    int start = 0;
    std::string seed;
    double grashof = 0.0;
    double hartmann = 0.0;
    std::set<int> gpus;

    /// @return Whether it is the run that `config` is, in everything that does not depend on where it was made.
    bool sameAs(const RunSeen& other) const { return number == other.number && point == other.point && start == other.start && seed == other.seed && grashof == other.grashof && hartmann == other.hartmann; }
};

/// @return The run that `run` is.
RunSeen seenOf(const SimulationConfig& run) {
    return {run.overallRunNumber(), run.sweepPoint, run.runNumber, starting_fields::seedOfTheRunText(run), run.grashof, run.hartmann, run.fieldDevices()};
}

} // namespace

// ------------------------------------------------------------------------------------------------------------------
// The configuration of each run
// ------------------------------------------------------------------------------------------------------------------

TEST(SweepRunsTest, ThereAreAsManyRunsAsPointsTimesTheRunsAtEachPoint) {
    EXPECT_EQ(usualFile().totalRuns(), (size_t)kTotalRuns);
    EXPECT_EQ(usualFile().sweep.points(), (size_t)kPoints);
    EXPECT_EQ(fileOf(1, true).totalRuns(), (size_t)kPoints);
}

TEST(SweepRunsTest, TheRunsAreNumberedPointByPointAndEachHasTheConstantsOfItsPointAndTheStartOfItsPlaceAtThePoint) {
    const std::vector<double> grashofs = {1000, 1000, 1000, 2000, 2000, 2000};
    const std::vector<double> hartmanns = {100, 200, 300, 100, 200, 300};
    for (int number = 1; number <= kTotalRuns; ++number) {
        SCOPED_TRACE(number);
        const SimulationConfig run = several_runs::configOfRun(usualFile(), number);
        const int point = (number - 1) / kStarts;
        EXPECT_EQ(run.overallRunNumber(), (size_t)number);
        EXPECT_EQ(run.sweepPoint, point + 1);
        EXPECT_EQ(run.runNumber, (number - 1) % kStarts + 1);
        EXPECT_EQ(run.grashof, grashofs[(size_t)point]);
        EXPECT_EQ(run.hartmann, hartmanns[(size_t)point]);
    }
}

TEST(SweepRunsTest, StartNDrawsWithTheSeedOfTheFilePlusNMinusOneAtEveryPoint) {
    for (int number = 1; number <= kTotalRuns; ++number) {
        SCOPED_TRACE(number);
        EXPECT_EQ(starting_fields::seedOfTheRunText(several_runs::configOfRun(usualFile(), number)), std::to_string(99 + (number - 1) % kStarts + 1));
    }
}

TEST(SweepRunsTest, EveryPointDrawsTheSameStartsSoThePointsDifferInTheirConstantsOnly) {
    for (int start = 1; start <= kStarts; ++start)
        for (int point = 1; point < kPoints; ++point)
            EXPECT_EQ(starting_fields::seedOfTheRunText(several_runs::configOfRun(usualFile(), start)), starting_fields::seedOfTheRunText(several_runs::configOfRun(usualFile(), point * kStarts + start)));
}

TEST(SweepRunsTest, AConstantThatIsNotARangeKeepsItsValueAtEveryPoint) {
    SimulationConfig config = usualFile();
    config.prandtl = 0.7;
    for (int number = 1; number <= kTotalRuns; ++number) EXPECT_EQ(several_runs::configOfRun(config, number).prandtl, 0.7) << number;
}

TEST(SweepRunsTest, AFileWithRangesAndOneStartAtEachPointMakesARunForEachPoint) {
    const SimulationConfig config = fileOf(1, true);
    for (int number = 1; number <= kPoints; ++number) {
        SCOPED_TRACE(number);
        const SimulationConfig run = several_runs::configOfRun(config, number);
        EXPECT_EQ(run.sweepPoint, number);
        EXPECT_EQ(run.runNumber, 1);
        EXPECT_EQ(starting_fields::seedOfTheRunText(run), "100");
    }
}

TEST(SweepRunsTest, TheConfigurationOfTheFileIsLeftAsItWasWhateverRunsAreMade) {
    const SimulationConfig config = usualFile();
    several_runs::configOfRun(config, kTotalRuns);
    EXPECT_EQ(config.sweepPoint, 1);
    EXPECT_EQ(config.runNumber, 1);
    EXPECT_EQ(config.grashof, SimulationConfig{}.grashof);
}

TEST(SweepRunsTest, ARunThatTheFileDoesNotHaveIsRefusedAndTheMessageSaysHowManyThereAre) {
    EXPECT_THROW(several_runs::configOfRun(usualFile(), 0), std::out_of_range);
    EXPECT_THROW(several_runs::configOfRun(usualFile(), -1), std::out_of_range);
    EXPECT_THROW(several_runs::configOfRun(usualFile(), kTotalRuns + 1), std::out_of_range);
    try {
        several_runs::configOfRun(usualFile(), kTotalRuns + 1);
        ADD_FAILURE() << "a run that the file does not have was made";
    } catch (const std::out_of_range& error) {
        EXPECT_STREQ(error.what(), "run 13 is not one of the 12 runs of the file");
    }
}

// ------------------------------------------------------------------------------------------------------------------
// What the terminal and Conv.out say
// ------------------------------------------------------------------------------------------------------------------

TEST(SweepRunsTest, EachRunStartsWithALineThatSaysWhichPointAndStartItIsItsConstantsAndItsSeed) {
    EXPECT_EQ(several_runs::headerOf(several_runs::configOfRun(usualFile(), 7)),
              "\nRun 7 of 12 (point 4 of 6, start 1 of 2): physics.grashof = 2000, physics.hartmann = 100; its random starting values are drawn with the seed 100.\n");
    EXPECT_EQ(several_runs::headerOf(several_runs::configOfRun(usualFile(), 4)),
              "\nRun 4 of 12 (point 2 of 6, start 2 of 2): physics.grashof = 1000, physics.hartmann = 200; its random starting values are drawn with the seed 101.\n");
}

TEST(SweepRunsTest, TheLineOfARunOfAFileWithOneStartAtEachPointSaysTheRunAndItsConstantsOnly) {
    EXPECT_EQ(several_runs::headerOf(several_runs::configOfRun(fileOf(1, true), 4)),
              "\nRun 4 of 6: physics.grashof = 2000, physics.hartmann = 100; its random starting values are drawn with the seed 100.\n");
}

TEST(SweepRunsTest, TheLineOfARunThatStartsFromNumbersSaysThatItStartsFromTheSameStateAsTheOthers) {
    EXPECT_EQ(several_runs::headerOf(several_runs::configOfRun(fileOf(kStarts, false), 4)),
              "\nRun 4 of 12 (point 2 of 6, start 2 of 2): physics.grashof = 1000, physics.hartmann = 200; no starting value is random, so it starts from the same state as the other runs.\n");
}

TEST(SweepRunsTest, AFileWithRangesOfOneNumberAndOneRunHasNoLineOnRuns) {
    SimulationConfig config;
    config.sweep.set("physics.grashof", ValueRange::of(1000, 1001, 1));
    EXPECT_EQ(several_runs::headerOf(config), "");
    EXPECT_EQ(several_runs::noteOnTheRuns(config), "");
}

TEST(SweepRunsTest, TheNoteOnTheRunsSaysThePointsTheRunsAtEachAndTheSeedsOfTheFirstAndTheLastStart) {
    EXPECT_EQ(several_runs::noteOnTheRuns(usualFile()),
              "The file asks for 12 runs, 2 at each of the 6 points of the ranges, one after the other (program.what_to_do_with_this_file), over physics.grashof (2 values: 1000, 2000) and "
              "physics.hartmann (3 values: 100, 200, 300): at each point, start n draws its random starting values with the seed initial.random_seed + n - 1, which is 100 for the first "
              "start and 101 for the last.");
}

TEST(SweepRunsTest, TheNoteOnTheRunsOfOneStartAtEachPointSaysThatTheRunsDifferInTheirConstantsOnly) {
    EXPECT_EQ(several_runs::noteOnTheRuns(fileOf(1, true)),
              "The file asks for 6 runs, one at each of the 6 points of the ranges, one after the other (program.what_to_do_with_this_file), over physics.grashof (2 values: 1000, 2000) and "
              "physics.hartmann (3 values: 100, 200, 300): every run draws its random starting values with the seed 100, so they differ in their constants only.");
}

TEST(SweepRunsTest, TheNoteOnTheRunsSaysWhenNothingIsRandomThatTheRunsAtAPointAreTheSame) {
    EXPECT_TRUE(contains(several_runs::noteOnTheRuns(fileOf(kStarts, false)), "but no starting value is random, so the runs at a point start from the same state, and differ only between points."));
    EXPECT_FALSE(contains(several_runs::noteOnTheRuns(fileOf(1, false)), "but no starting value is random")) << "one run at each point has no other run at its point to be the same as";
}

TEST(SweepRunsTest, TheNoteOnTheRunsSaysHowTheRunsGoAtTheSameTimeOnSeveralGpus) {
    SimulationConfig config = usualFile();
    config.gpuOfEachRunAtTheSameTime = std::vector<int>{0, 1};
    EXPECT_TRUE(contains(several_runs::noteOnTheRuns(config), "12 runs, 2 at each of the 6 points of the ranges, 2 at a time, on GPUs 0 and 1 (program.what_to_do_with_this_file and program.use_gpus)"))
        << several_runs::noteOnTheRuns(config);
}

TEST(SweepRunsTest, TheListOfFoldersSaysTheConstantsTheStartAndTheSeedOfEachRun) {
    const std::string list = several_runs::listFolders(usualFile(), foldersOfTheFirst(kTotalRuns));
    EXPECT_TRUE(contains(list, "\nThe 12 runs, and the folders that hold their files:\n")) << list;
    EXPECT_TRUE(contains(list, "  run 1 (physics.grashof = 1000, physics.hartmann = 100; start 1; seed 100): output_1\n")) << list;
    EXPECT_TRUE(contains(list, "  run 4 (physics.grashof = 1000, physics.hartmann = 200; start 2; seed 101): output_4\n")) << list;
    EXPECT_TRUE(contains(list, "  run 12 (physics.grashof = 2000, physics.hartmann = 300; start 2; seed 101): output_12\n")) << list;
}

TEST(SweepRunsTest, TheListOfFoldersOfOneStartAtEachPointNeedsNoStartAndOfNothingRandomNoSeed) {
    EXPECT_TRUE(contains(several_runs::listFolders(fileOf(1, true), foldersOfTheFirst(kPoints)), "  run 2 (physics.grashof = 1000, physics.hartmann = 200; seed 100): output_2\n"));
    EXPECT_TRUE(contains(several_runs::listFolders(fileOf(1, false), foldersOfTheFirst(kPoints)), "  run 2 (physics.grashof = 1000, physics.hartmann = 200): output_2\n"));
    EXPECT_TRUE(contains(several_runs::listFolders(fileOf(kStarts, false), foldersOfTheFirst(kTotalRuns)), "  run 2 (physics.grashof = 1000, physics.hartmann = 100; start 2): output_2\n"));
}

// ------------------------------------------------------------------------------------------------------------------
// What Conv.out says of the run
// ------------------------------------------------------------------------------------------------------------------

TEST(SweepRunsTest, ConvOutSaysWhichRunItIsItsPointAndStartAndTheConstantsOfItsPoint) {
    const std::vector<std::string> notes = starting_fields::notesOnTheStart(several_runs::configOfRun(usualFile(), 4));
    ASSERT_GE(notes.size(), 2u);
    EXPECT_EQ(notes[0], " This is run 4 of 12 (point 2 of 6, start 2 of 2), with physics.grashof = 1000, physics.hartmann = 200.");
    EXPECT_EQ(notes[1], " Starting values are drawn at random, with the seed 101 (initial.random_seed = 100 plus 1): pressure from uniform(0, 1).");
}

TEST(SweepRunsTest, ConvOutOfARunOfOneStartAtEachPointNamesTheRunAndTheConstantsAndSaysTheSeedOfTheFile) {
    const std::vector<std::string> notes = starting_fields::notesOnTheStart(several_runs::configOfRun(fileOf(1, true), 4));
    ASSERT_GE(notes.size(), 2u);
    EXPECT_EQ(notes[0], " This is run 4 of 6, with physics.grashof = 2000, physics.hartmann = 100.");
    EXPECT_EQ(notes[1], " Starting values are drawn at random, with initial.random_seed = 100: pressure from uniform(0, 1).");
}

TEST(SweepRunsTest, ConvOutOfARunOfAFileWithoutRangesSaysItIsOneOfTheRunsOfProgramNumberOfRuns) {
    SimulationConfig config = fileOf(3, true);
    config.sweep.clear("physics.grashof");
    config.sweep.clear("physics.hartmann");
    EXPECT_EQ(starting_fields::notesOnTheStart(several_runs::configOfRun(config, 2)).front(), " This is run 2 of 3 (program.what_to_do_with_this_file).");
}

// ------------------------------------------------------------------------------------------------------------------
// The loop, one run after the other
// ------------------------------------------------------------------------------------------------------------------

TEST(SweepRunsTest, TheLoopMakesEveryRunOfEveryPointInTheOrderOfTheirNumbers) {
    std::vector<size_t> numbers;
    several_runs::forEachRun(usualFile(), [&](const SimulationConfig& run) { numbers.push_back(run.overallRunNumber()); });
    std::vector<size_t> expected;
    for (size_t number = 1; number <= (size_t)kTotalRuns; ++number) expected.push_back(number);
    EXPECT_EQ(numbers, expected);
}

TEST(SweepRunsTest, TheLoopStopsAtTheFirstRunThatFailsAndNamesItByItsNumberOverAllThePoints) {
    int made = 0;
    const std::string message = runtimeErrorOf([&] {
        several_runs::forEachRun(usualFile(), [&](const SimulationConfig& run) {
            ++made;
            if (run.overallRunNumber() == 5) throw std::runtime_error("the GPU ran out of memory");
        });
    });
    EXPECT_EQ(message, "run 5 of 12 failed: the GPU ran out of memory");
    EXPECT_EQ(made, 5);
}

TEST(SweepRunsTest, ARunOfAFileWithRangesIsNamedEvenWhenTheFileHasOneRunAtOnePoint) {
    SimulationConfig config;
    config.sweep.set("physics.grashof", ValueRange::of(1000, 1001, 1));
    EXPECT_EQ(invalidArgumentOf([&] { several_runs::forEachRun(config, [](const SimulationConfig&) { throw std::invalid_argument("not a plan"); }); }), "not a plan");
}

// ------------------------------------------------------------------------------------------------------------------
// The loop, at the same time on several GPUs
// ------------------------------------------------------------------------------------------------------------------

namespace {

/// What the runs that a loop at the same time makes were: each run once, with where it was made.
class RunsMade {
public:
    /// @brief Notes that `run` was made.
    void note(const SimulationConfig& run) {
        const std::lock_guard<std::mutex> lock(mutex_);
        seen_.emplace(run.overallRunNumber(), seenOf(run));
        ++made_;
    }

    /// @return How many times a run was made, counting a run that was made twice twice.
    int made() const { return made_; }

    /// @return What each run was, by its number.
    const std::map<size_t, RunSeen>& seen() const { return seen_; }

private:
    std::mutex mutex_;
    std::map<size_t, RunSeen> seen_;
    std::atomic<int> made_{0};
};

} // namespace

TEST(SweepRunsTest, EveryRunIsMadeOnceWithTheConstantsStartAndSeedThatItHasOneAfterTheOther) {
    RunsMade inTurn;
    several_runs::forEachRun(usualFile(), [&](const SimulationConfig& run) { inTurn.note(run); });
    RunsMade together;
    several_runs::forEachRunOnWorkers(usualFile(), {0, 1}, [&](const SimulationConfig& run) { together.note(run); });
    EXPECT_EQ(together.made(), kTotalRuns);
    ASSERT_EQ(together.seen().size(), inTurn.seen().size());
    for (const auto& [number, seen] : inTurn.seen()) EXPECT_TRUE(seen.sameAs(together.seen().at(number))) << "run " << number;
}

TEST(SweepRunsTest, EachRunAtTheSameTimeHasEveryFieldOnTheGpuOfItsWorker) {
    RunsMade together;
    several_runs::forEachRunOnWorkers(usualFile(), {3, 5}, [&](const SimulationConfig& run) { together.note(run); });
    for (const auto& [number, seen] : together.seen()) EXPECT_TRUE(seen.gpus == std::set<int>{3} || seen.gpus == std::set<int>{5}) << "run " << number;
}

TEST(SweepRunsTest, ARunAtTheSameTimeGoesOnTheGpuOfOneWorkerThatDoesNotChangeBetweenItsRuns) {
    std::mutex mutex;
    std::map<std::thread::id, std::set<int>> gpusOfThread;
    several_runs::forEachRunOnWorkers(usualFile(), {0, 1}, [&](const SimulationConfig& run) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const std::lock_guard<std::mutex> lock(mutex);
        gpusOfThread[std::this_thread::get_id()].insert(*run.fieldDevices().begin());
    });
    for (const auto& [thread, gpus] : gpusOfThread) EXPECT_EQ(gpus.size(), 1u) << "a thread made runs on more than one GPU";
}

TEST(SweepRunsTest, TwoRunsGoAtTheSameTimeOnTwoListedGpusAndOnOneGpuListedTwice) {
    for (const std::vector<int>& gpus : {std::vector<int>{0, 1}, std::vector<int>{0, 0}}) {
        SCOPED_TRACE(gpus[1]);
        std::atomic<int> started{0};
        std::atomic<int> sawBothStart{0};
        several_runs::forEachRunOnWorkers(usualFile(), gpus, [&](const SimulationConfig&) {
            ++started;
            const auto giveUp = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (started < 2 && std::chrono::steady_clock::now() < giveUp) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            if (started >= 2) ++sawBothStart;
        });
        EXPECT_EQ(sawBothStart, kTotalRuns);
    }
}

TEST(SweepRunsTest, OneListedGpuMakesTheRunsOneAfterTheOtherInTheOrderOfTheirNumbers) {
    std::vector<size_t> numbers;
    several_runs::forEachRunOnWorkers(usualFile(), {0}, [&](const SimulationConfig& run) { numbers.push_back(run.overallRunNumber()); });
    EXPECT_EQ(numbers.size(), (size_t)kTotalRuns);
    for (size_t index = 0; index < numbers.size(); ++index) EXPECT_EQ(numbers[index], index + 1);
}

TEST(SweepRunsTest, ARunAtTheSameTimeThatFailsStopsTheRunsThatHaveNotBegunAndIsNamedByItsNumber) {
    std::atomic<int> began{0};
    const std::string message = runtimeErrorOf([&] {
        several_runs::forEachRunOnWorkers(usualFile(), {0, 1}, [&](const SimulationConfig& run) {
            ++began;
            if (run.overallRunNumber() == 1) throw std::runtime_error("the GPU ran out of memory");
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
        });
    });
    EXPECT_EQ(message, "run 1 of 12 failed: the GPU ran out of memory");
    EXPECT_LE(began, 2) << "only the runs that were going began";
}

TEST(SweepRunsTest, TheFirstFailureInTheOrderOfTheRunsIsTheOneThatIsReported) {
    const std::string message = runtimeErrorOf([&] {
        several_runs::forEachRunOnWorkers(usualFile(), {0, 1, 0}, [](const SimulationConfig& run) { throw std::runtime_error("run " + std::to_string(run.overallRunNumber()) + " says no"); });
    });
    EXPECT_EQ(message, "run 1 of 12 failed: run 1 says no");
}

TEST(SweepRunsTest, AFileOfOneRunAtTheSameTimePassesOnWhatItThrowsAsItWasThrown) {
    EXPECT_EQ(invalidArgumentOf([&] { several_runs::forEachRunOnWorkers(SimulationConfig{}, {0, 1}, [](const SimulationConfig&) { throw std::invalid_argument("not a plan"); }); }), "not a plan");
}

TEST(SweepRunsTest, MoreListedGpusThanRunsIsNoTroubleAndMakesEveryRunOnce) {
    RunsMade together;
    several_runs::forEachRunOnWorkers(fileOf(1, true), {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, [&](const SimulationConfig& run) { together.note(run); });
    EXPECT_EQ(together.made(), kPoints);
    EXPECT_EQ(together.seen().size(), (size_t)kPoints);
}

TEST(SweepRunsTest, FewerThanOneRunIsRefusedByTheLoopAtTheSameTimeToo) {
    SimulationConfig config;
    config.numberOfRuns = 0;
    EXPECT_EQ(invalidArgumentOf([&] { several_runs::forEachRunOnWorkers(config, {0, 1}, [](const SimulationConfig&) {}); }), "the number of runs in program.what_to_do_with_this_file is 0, and must be at least 1");
}
