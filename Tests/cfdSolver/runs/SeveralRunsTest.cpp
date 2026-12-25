/**
 * @file SeveralRunsTest.cpp
 * @brief GoogleTest verification, without a GPU, of the runs that a file asks for with a number in brackets after program.what_to_do_with_this_file, as in run(8): how the setting is read, the seed that each run draws its random
 * starting values with, what Conv.out and the terminal say of each run, the loop that makes the runs, and the list of the runs' folders.
 *
 * The grid of the tests is 2 x 3 x 4 intervals (StartingValueFiles.h). Whole runs, and the reports that ask the computer about its GPUs, are tested with the solver, in
 * CfdSimulationInitialFieldsTest.cu, CfdTimeSequenceTest.cu and SpeedMeasurementTest.cu; the figures that the estimate and the speed report give for several runs, in
 * ResourceEstimateTest.cpp; the table of the Lyapunov exponents over the runs, in CfdLyapunovReportTest.cpp.
 */
#include <gtest/gtest.h>

#include <filesystem>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/TextChecks.h"
#include "common/ThrownErrors.h"
#include "config/RandomStart.h"
#include "config/SimulationConfig.h"
#include "config/SimulationConfigSchema.h"
#include "runs/SeveralRuns.h"
#include "setup/RandomField.h"
#include "setup/StartingFields.h"
#include "setup/StartingValueConfigs.h"
#include "setup/StartingValueFiles.h"

namespace {

using initial_fields_file::Field;
using nlohmann::json;
using starting_value_configs::configWith;
using starting_value_configs::loaded;
using starting_value_configs::problemsOf;
using starting_value_configs::sectionText;
using starting_value_files::smallGrid;
using test_errors::invalidArgumentOf;
using test_errors::runtimeErrorOf;
using test_text::contains;

constexpr int kLargestSeed = std::numeric_limits<int>::max(); ///< 2147483647, the largest whole number that a seed can be.

/// @return The text of the program section that asks for `runs` runs.
std::string programAsking(int runs) { return sectionText("program", "{ \"what_to_do_with_this_file\": \"run(" + std::to_string(runs) + ")\" }"); }

/// @return The text of the initial section that starts the pressure at random, and gives `seed`, which is the text of a number or "null".
std::string initialDrawingWith(const std::string& seed) { return sectionText("initial", "{ \"pressure\": \"uniform(0, 1)\", \"random_seed\": " + seed + " }"); }

/// @return The text of the initial section that gives every field a number, and `seed`.
std::string initialOfNumbersWith(const std::string& seed) { return sectionText("initial", "{ \"pressure\": 0.5, \"random_seed\": " + seed + " }"); }

/// @return The configuration that asks for `runs` runs and starts the pressure at random with the seed `seed`.
SimulationConfig drawingInRuns(int runs, int seed) { return loaded({programAsking(runs), initialDrawingWith(std::to_string(seed))}, "double"); }

/// @return What loading a configuration that asks for `runs` runs, with the initial section `initial`, says is wrong with it; empty if it loads.
std::string problemsOfRuns(int runs, const std::string& initial) { return problemsOf({programAsking(runs), initial}, "double"); }

/// @return The values that the run that `config` is draws for the pressure.
std::vector<double> pressureOf(const SimulationConfig& config) { return starting_fields::cellValuesOf<double>(config, Field::Pressure, smallGrid()).cells; }

} // namespace

// ------------------------------------------------------------------------------------------------------------------
// The setting
// ------------------------------------------------------------------------------------------------------------------

TEST(SeveralRunsTest, TheNumberOfRunsIsInBracketsAfterTheActionsThatMakeOrRehearseRunsAndIsOneWhereTheFileGivesNone) {
    const config_schema::Setting* setting = config_schema::findSetting("program", "what_to_do_with_this_file");
    ASSERT_NE(setting, nullptr);
    for (const char* name : {"run", "check_settings"}) EXPECT_TRUE(setting->optionNamed(name)->takesARunCount) << name;
    EXPECT_FALSE(setting->optionNamed("find_largest_grid")->takesARunCount);
    EXPECT_EQ(setting->valueOf(SimulationConfig{}), json("run"));
    EXPECT_EQ(SimulationConfig{}.numberOfRuns, 1);
    EXPECT_EQ(SimulationConfig{}.runNumber, 1);
}

TEST(SeveralRunsTest, TheEarlierSettingForTheNumberOfRunsIsNoSettingAnyMore) {
    EXPECT_EQ(config_schema::findSetting("program", "number_of_runs"), nullptr);
}

TEST(SeveralRunsTest, AFileThatDoesNotSayHowManyRunsMakesOneAndAFileCanAskForSeveral) {
    EXPECT_EQ(loaded({}, "double").numberOfRuns, 1);
    EXPECT_EQ(loaded({programAsking(5)}, "double").numberOfRuns, 5);
    EXPECT_EQ(loaded({programAsking(5)}, "double").runNumber, 1) << "the runs are numbered by the program, not by the file";
}

TEST(SeveralRunsTest, TheNumberOfRunsReadsBackInBracketsAfterTheActionAndOneRunReadsBackAsTheActionAlone) {
    const config_schema::LoadedConfig loadedConfig = config_schema::loadConfig(configWith({programAsking(7)}, "double"), "the test");
    const config_schema::Setting* setting = config_schema::findSetting("program", "what_to_do_with_this_file");
    EXPECT_EQ(setting->valueOf(loadedConfig.config), json("run(7)"));
    EXPECT_TRUE(contains(config_schema::renderResolvedSettings(loadedConfig), "what_to_do_with_this_file = \"run(7)\"")) << config_schema::renderResolvedSettings(loadedConfig);
    EXPECT_EQ(setting->valueOf(loaded({programAsking(1)}, "double")), json("run"));
}

/// @return What loading a file whose program.what_to_do_with_this_file is the text `action` says is wrong with it; empty if it loads.
std::string problemsOfAction(const std::string& action) { return problemsOf({sectionText("program", "{ \"what_to_do_with_this_file\": \"" + action + "\" }")}, "double"); }

TEST(SeveralRunsTest, FewerThanOneRunAndANumberThatIsNotWholeAreRefused) {
    const std::string tail = "\", must be a whole number of at least 1";
    EXPECT_TRUE(contains(problemsOfAction("run(0)"), "the number of runs in the brackets, \"0" + tail)) << problemsOfAction("run(0)");
    EXPECT_TRUE(contains(problemsOfAction("run(-3)"), "the number of runs in the brackets, \"-3" + tail));
    EXPECT_TRUE(contains(problemsOfAction("run(2.5)"), "the number of runs in the brackets, \"2.5" + tail));
    EXPECT_TRUE(contains(problemsOfAction("run(many)"), "the number of runs in the brackets, \"many" + tail));
    EXPECT_TRUE(contains(problemsOfAction("run(8"), "program.what_to_do_with_this_file")) << problemsOfAction("run(8");
    EXPECT_EQ(problemsOfAction("run(1)"), "");
}

TEST(SeveralRunsTest, AnActionThatTakesNoNumberOfRunsIsRefusedWithOneAndSaysWhichActionsTakeOne) {
    const std::string problems = problemsOfAction("find_largest_grid(3)");
    EXPECT_TRUE(contains(problems, "\"find_largest_grid\" takes no number of runs.")) << problems;
    EXPECT_TRUE(contains(problems, "run and check_settings may be followed by a number of runs in brackets, as in run(8).")) << problems;
}

TEST(SeveralRunsTest, TheActionAndTheNumberOfRunsMayBeWrittenInAnyCaseAndWithSpaces) {
    EXPECT_EQ(loaded({programAsking(4)}, "double").numberOfRuns, 4);
    for (const char* action : {"RUN(4)", "Run( 4 )", "run (4)", "run(4.0)"}) {
        SCOPED_TRACE(action);
        EXPECT_EQ(problemsOfAction(action), "");
    }
}

/// The example of the documentation loads, and asks for what the text around it says.
TEST(SeveralRunsTest, TheExampleOfTheDocumentationLoadsAndAsksForTenRunsFromTheSeedsOneHundredToOneHundredAndNine) {
    const config_schema::Setting* setting = config_schema::findSetting("program", "what_to_do_with_this_file");
    ASSERT_NE(setting, nullptr);
    const size_t begin = setting->details.find("    \"program\": {");
    ASSERT_NE(begin, std::string::npos) << "the example is missing from the documentation";
    const json example = json::parse("{" + setting->details.substr(begin) + "}");
    json document = json::parse(configWith({}, "double"));
    document["program"] = example["program"];
    document["initial"] = example["initial"];
    const SimulationConfig config = config_schema::loadConfig(document.dump(), "the test").config;
    EXPECT_EQ(config.numberOfRuns, 10);
    EXPECT_EQ(config.initialRandomSeed, std::optional<int>(100));
    EXPECT_EQ(starting_fields::seedOfTheRunText(several_runs::configOfRun(config, 10)), "109");
    EXPECT_TRUE(contains(setting->details, "with the seeds 100 to 109"));
}

// ------------------------------------------------------------------------------------------------------------------
// The seed of each run
// ------------------------------------------------------------------------------------------------------------------

TEST(SeveralRunsTest, RunNDrawsWithTheSeedOfTheFilePlusNMinusOne) {
    const SimulationConfig config = drawingInRuns(4, 100);
    for (int run = 1; run <= 4; ++run) {
        SCOPED_TRACE(run);
        const SimulationConfig thisRun = several_runs::configOfRun(config, run);
        EXPECT_EQ(starting_fields::seedOfTheRunText(thisRun), std::to_string(99 + run));
        EXPECT_EQ(pressureOf(thisRun), random_field::draw<double>(RandomStart::uniform(0.0, 1.0), 99 + run, (int)Field::Pressure, starting_value_files::countOf(Field::Pressure)));
    }
}

TEST(SeveralRunsTest, TheValuesOfRunNAreThoseOfASingleRunThatIsGivenTheSeedOfRunN) {
    const SimulationConfig several = drawingInRuns(3, 100);
    const SimulationConfig single = loaded({initialDrawingWith("102")}, "double");
    EXPECT_EQ(pressureOf(several_runs::configOfRun(several, 3)), pressureOf(single));
}

TEST(SeveralRunsTest, TheFirstRunDrawsWithTheSeedOfTheFileSoAFileThatMakesOneRunDoesWhatItAlwaysDid) {
    const SimulationConfig single = loaded({initialDrawingWith("100")}, "double");
    EXPECT_EQ(starting_fields::seedOfTheRunText(single), "100");
    EXPECT_EQ(pressureOf(several_runs::configOfRun(drawingInRuns(3, 100), 1)), pressureOf(single));
    EXPECT_EQ(pressureOf(drawingInRuns(3, 100)), pressureOf(single)) << "a configuration that no run has numbered is the first run";
}

TEST(SeveralRunsTest, TheRunsDrawDifferentStarts) {
    const SimulationConfig config = drawingInRuns(3, 5);
    EXPECT_NE(pressureOf(several_runs::configOfRun(config, 1)), pressureOf(several_runs::configOfRun(config, 2)));
    EXPECT_NE(pressureOf(several_runs::configOfRun(config, 2)), pressureOf(several_runs::configOfRun(config, 3)));
}

TEST(SeveralRunsTest, NoSeedIsNeededWhenNoStartingValueIsRandomHoweverManyRunsAreAsked) {
    EXPECT_EQ(problemsOf({programAsking(5)}, "double"), "") << "the initial section may be left out altogether";
    EXPECT_EQ(problemsOfRuns(5, initialOfNumbersWith("null")), "") << "and the seed may be null beside numbers";
    EXPECT_EQ(problemsOfRuns(5, sectionText("initial", R"({ "pressure": 0.5 })")), "") << "or left out of the section";
    EXPECT_FALSE(loaded({programAsking(5)}, "double").initialRandomSeed.has_value());
}

TEST(SeveralRunsTest, ASeedIsNeededWhenAStartIsRandomHoweverManyRunsAreAskedJustAsForOneRun) {
    for (const int runs : {1, 5}) {
        SCOPED_TRACE(runs);
        const std::string message = problemsOfRuns(runs, sectionText("initial", R"json({ "pressure": "uniform(0, 1)" })json"));
        EXPECT_TRUE(contains(message, "initial.random_seed is null, but initial.pressure starts from random values")) << message;
        EXPECT_NE(problemsOfRuns(runs, initialDrawingWith("null")), "");
    }
}

TEST(SeveralRunsTest, TheSeedOfTheLastRunMustBeASeed) {
    const std::string message = problemsOfRuns(2, initialDrawingWith(std::to_string(kLargestSeed)));
    EXPECT_TRUE(contains(message, "has 1 problem")) << message;
    EXPECT_TRUE(contains(message, "The seed of run 2 is initial.random_seed (2147483647) plus 1, which is 2147483648, and a seed must not exceed 2147483647.")) << message;
    EXPECT_TRUE(contains(message, "Give initial.random_seed a smaller number, or ask program.what_to_do_with_this_file for fewer runs.")) << message;
    EXPECT_NE(problemsOfRuns(10, initialDrawingWith(std::to_string(kLargestSeed - 8))), "") << "the tenth run would be seed 2147483648";
    EXPECT_EQ(problemsOfRuns(10, initialDrawingWith(std::to_string(kLargestSeed - 9))), "") << "the tenth run is exactly the largest seed";
    EXPECT_EQ(problemsOfRuns(1, initialDrawingWith(std::to_string(kLargestSeed))), "") << "a single run draws with the seed itself";
}

TEST(SeveralRunsTest, ASeedThatNothingUsesIsNotRefusedForBeingTooLargeForTheLastRun) {
    EXPECT_EQ(problemsOfRuns(5, initialOfNumbersWith(std::to_string(kLargestSeed))), "");
}

TEST(SeveralRunsTest, ARunWhoseSeedIsTooLargeIsRefusedWhereItIsDrawnToo) {
    SimulationConfig config = loaded({initialDrawingWith(std::to_string(kLargestSeed))}, "double");
    config.numberOfRuns = 2;
    EXPECT_NO_THROW(pressureOf(several_runs::configOfRun(config, 1)));
    const std::string message = invalidArgumentOf([&] { pressureOf(several_runs::configOfRun(config, 2)); });
    EXPECT_TRUE(contains(message, "The seed of run 2 is initial.random_seed (2147483647) plus 1, which is 2147483648")) << message;
}

// ------------------------------------------------------------------------------------------------------------------
// What Conv.out says
// ------------------------------------------------------------------------------------------------------------------

TEST(SeveralRunsTest, TheNotesOfOneOfSeveralRunsSayWhichRunItIsAndWhichSeedItDrewWith) {
    const std::vector<std::string> notes = starting_fields::notesOnTheStart(several_runs::configOfRun(drawingInRuns(10, 100), 3));
    ASSERT_EQ(notes.size(), 3u);
    EXPECT_EQ(notes[0], " This is run 3 of 10 (program.what_to_do_with_this_file).");
    EXPECT_EQ(notes[1], " Starting values are drawn at random, with the seed 102 (initial.random_seed = 100 plus 2): pressure from uniform(0, 1).");
    EXPECT_EQ(notes[2], " The other fields start from the numbers of the initial section: temperature_deviation = 1e-06, x_velocity = 1e-05, y_velocity = 1e-06, z_velocity = 1e-06.");
}

TEST(SeveralRunsTest, TheNotesOfTheFirstOfSeveralRunsGiveTheSeedOfTheFileAsThatSeedPlusZero) {
    const std::vector<std::string> notes = starting_fields::notesOnTheStart(several_runs::configOfRun(drawingInRuns(2, 7), 1));
    ASSERT_EQ(notes.size(), 3u);
    EXPECT_EQ(notes[0], " This is run 1 of 2 (program.what_to_do_with_this_file).");
    EXPECT_TRUE(contains(notes[1], "with the seed 7 (initial.random_seed = 7 plus 0)")) << notes[1];
}

TEST(SeveralRunsTest, TheNotesOfARunThatStartsFromNumbersOnlySayJustWhichRunItIs) {
    const std::vector<std::string> notes = starting_fields::notesOnTheStart(several_runs::configOfRun(loaded({programAsking(3)}, "double"), 2));
    ASSERT_EQ(notes.size(), 1u);
    EXPECT_EQ(notes[0], " This is run 2 of 3 (program.what_to_do_with_this_file).");
}

TEST(SeveralRunsTest, AFileThatMakesOneRunHasTheNotesItAlwaysHadAndNoLineOnRuns) {
    EXPECT_TRUE(starting_fields::notesOnTheStart(loaded({}, "double")).empty());
    const std::vector<std::string> notes = starting_fields::notesOnTheStart(loaded({initialDrawingWith("3")}, "double"));
    ASSERT_EQ(notes.size(), 2u);
    EXPECT_EQ(notes[0], " Starting values are drawn at random, with initial.random_seed = 3: pressure from uniform(0, 1).");
}

// ------------------------------------------------------------------------------------------------------------------
// What the terminal says
// ------------------------------------------------------------------------------------------------------------------

TEST(SeveralRunsTest, TheConfigurationOfARunIsTheOneOfTheFileWithOnlyItsNumberChanged) {
    const SimulationConfig config = drawingInRuns(4, 9);
    const SimulationConfig third = several_runs::configOfRun(config, 3);
    EXPECT_EQ(third.runNumber, 3);
    EXPECT_EQ(third.numberOfRuns, 4);
    EXPECT_EQ(third.initialRandomSeed, std::optional<int>(9));
    EXPECT_EQ(third.gridIntervals.x, config.gridIntervals.x);
    EXPECT_EQ(config.runNumber, 1) << "the configuration of the file is not changed";
}

TEST(SeveralRunsTest, EachRunStartsWithALineThatSaysWhichRunItIsAndWhichSeedItDrawsWith) {
    const SimulationConfig config = drawingInRuns(3, 100);
    EXPECT_EQ(several_runs::headerOf(several_runs::configOfRun(config, 2)), "\nRun 2 of 3: its random starting values are drawn with the seed 101.\n");
    EXPECT_EQ(several_runs::headerOf(several_runs::configOfRun(config, 3)), "\nRun 3 of 3: its random starting values are drawn with the seed 102.\n");
}

TEST(SeveralRunsTest, TheLineOfARunThatStartsFromNumbersSaysThatEveryRunStartsFromTheSameState) {
    const SimulationConfig config = loaded({programAsking(3)}, "double");
    EXPECT_EQ(several_runs::headerOf(several_runs::configOfRun(config, 2)), "\nRun 2 of 3: no starting value is random, so it starts from the same state as the other runs.\n");
}

TEST(SeveralRunsTest, AFileThatMakesOneRunPrintsNoLineOnRuns) {
    EXPECT_EQ(several_runs::headerOf(loaded({initialDrawingWith("4")}, "double")), "");
    EXPECT_EQ(several_runs::noteOnTheRuns(loaded({initialDrawingWith("4")}, "double")), "");
    EXPECT_EQ(several_runs::listFolders(loaded({}, "double"), {"output_1"}), "");
}

TEST(SeveralRunsTest, TheNoteOnTheRunsGivesTheSeedsOfTheFirstAndTheLastRun) {
    EXPECT_EQ(several_runs::noteOnTheRuns(drawingInRuns(10, 100)),
              "The file asks for 10 runs, one after the other (program.what_to_do_with_this_file): run n draws its random starting values with the seed initial.random_seed + n - 1, "
              "which is 100 for the first run and 109 for the last.");
}

TEST(SeveralRunsTest, TheNoteOnTheRunsSaysThatTheRunsAreTheSameWhenNothingIsRandom) {
    EXPECT_EQ(several_runs::noteOnTheRuns(loaded({programAsking(4)}, "double")),
              "The file asks for 4 runs, one after the other (program.what_to_do_with_this_file), but no starting value is random, so every run starts from the same state.");
}

TEST(SeveralRunsTest, EverySettingTheLinesOnTheRunsNameExists) {
    for (const std::string& path : {std::string("program.what_to_do_with_this_file"), std::string("initial.random_seed")})
        EXPECT_NE(config_schema::findSetting(path.substr(0, path.find('.')), path.substr(path.find('.') + 1)), nullptr) << path;
    EXPECT_TRUE(contains(several_runs::noteOnTheRuns(drawingInRuns(2, 1)), "program.what_to_do_with_this_file"));
    EXPECT_TRUE(contains(several_runs::noteOnTheRuns(drawingInRuns(2, 1)), "initial.random_seed"));
}

TEST(SeveralRunsTest, TheListOfFoldersSaysWhichRunIsInWhichFolderWithTheSeedOfEach) {
    const std::vector<std::filesystem::path> folders = {"./output_5", "output_6", "output_7"};
    EXPECT_EQ(several_runs::listFolders(drawingInRuns(3, 100), folders),
              "\nThe 3 runs, and the folders that hold their files:\n  run 1 (seed 100): output_5\n  run 2 (seed 101): output_6\n  run 3 (seed 102): output_7\n");
}

TEST(SeveralRunsTest, TheListOfFoldersOfRunsThatStartFromNumbersHasNoSeeds) {
    EXPECT_EQ(several_runs::listFolders(loaded({programAsking(2)}, "double"), {"output_1", "output_2"}),
              "\nThe 2 runs, and the folders that hold their files:\n  run 1: output_1\n  run 2: output_2\n");
}

// ------------------------------------------------------------------------------------------------------------------
// The loop
// ------------------------------------------------------------------------------------------------------------------

TEST(SeveralRunsTest, TheLoopMakesEveryRunInOrderWithItsOwnConfiguration) {
    std::vector<int> numbers;
    std::vector<std::string> seeds;
    several_runs::forEachRun(drawingInRuns(4, 10), [&](const SimulationConfig& run) {
        numbers.push_back(run.runNumber);
        seeds.push_back(starting_fields::seedOfTheRunText(run));
    });
    EXPECT_EQ(numbers, (std::vector<int>{1, 2, 3, 4}));
    EXPECT_EQ(seeds, (std::vector<std::string>{"10", "11", "12", "13"}));
}

TEST(SeveralRunsTest, AFileThatMakesOneRunMakesOneRun) {
    int made = 0;
    several_runs::forEachRun(loaded({}, "double"), [&](const SimulationConfig& run) {
        EXPECT_EQ(run.runNumber, 1);
        ++made;
    });
    EXPECT_EQ(made, 1);
}

TEST(SeveralRunsTest, TheLoopStopsAtTheFirstRunThatFailsAndSaysWhichRunItWasAndWhy) {
    int made = 0;
    const std::string message = runtimeErrorOf([&] {
        several_runs::forEachRun(drawingInRuns(5, 1), [&](const SimulationConfig& run) {
            ++made;
            if (run.runNumber == 2) throw std::runtime_error("the GPU ran out of memory");
        });
    });
    EXPECT_EQ(message, "run 2 of 5 failed: the GPU ran out of memory");
    EXPECT_EQ(made, 2) << "the runs after the failure are not made";
}

TEST(SeveralRunsTest, AnyKindOfFailureOfOneOfSeveralRunsIsReportedWithItsRun) {
    const std::string message = runtimeErrorOf([&] {
        several_runs::forEachRun(drawingInRuns(3, 1), [](const SimulationConfig&) { throw std::invalid_argument("the fields are on more than one GPU"); });
    });
    EXPECT_EQ(message, "run 1 of 3 failed: the fields are on more than one GPU");
}

TEST(SeveralRunsTest, TheFailureOfASingleRunIsPassedOnAsItWasThrown) {
    EXPECT_EQ(invalidArgumentOf([&] { several_runs::forEachRun(loaded({}, "double"), [](const SimulationConfig&) { throw std::invalid_argument("not a plan"); }); }), "not a plan");
    EXPECT_EQ(runtimeErrorOf([&] { several_runs::forEachRun(loaded({}, "double"), [](const SimulationConfig&) { throw std::runtime_error("no folder"); }); }), "no folder");
}

TEST(SeveralRunsTest, FewerThanOneRunIsRefusedByTheLoopToo) {
    SimulationConfig config;
    config.numberOfRuns = 0;
    EXPECT_EQ(invalidArgumentOf([&] { several_runs::forEachRun(config, [](const SimulationConfig&) {}); }), "the number of runs in program.what_to_do_with_this_file is 0, and must be at least 1");
}
