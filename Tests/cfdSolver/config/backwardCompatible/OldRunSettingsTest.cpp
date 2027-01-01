/**
 * @file OldRunSettingsTest.cpp
 * @brief GoogleTest verification, without a GPU, that a configuration file written for the run settings of earlier versions loads as it always did: the number of runs, the two
 * lists of GPUs, and the switches that went with a number are rewritten as the settings that took their place, and what cannot be carried over is said.
 *
 * What the loader does with the rewritten file, and the settings of today themselves, are tested in SimulationConfigSchemaTest.cpp and SeveralRunsTest.cpp.
 */
#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "config/backwardCompatible/OldRunSettings.h"

namespace {

using nlohmann::json;
using backward_compatible::OldRunSettings;

/// @return Whether `text` holds `part`.
bool says(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

/// @return What translating `file`, which is rewritten, found that it could not carry over.
std::vector<std::string> problemsOfTranslating(json& file) { return OldRunSettings(file).translate(); }

/// @return `file` rewritten, expecting that nothing was found that could not be carried over.
json translated(json file) {
    const std::vector<std::string> problems = problemsOfTranslating(file);
    EXPECT_TRUE(problems.empty()) << (problems.empty() ? "" : problems.front());
    return file;
}

/// @return The one thing that translating `file` could not carry over; expects there to be exactly one.
std::string theOneProblemOf(json file) {
    const std::vector<std::string> problems = problemsOfTranslating(file);
    EXPECT_EQ(problems.size(), 1u) << file.dump();
    return problems.empty() ? "" : problems.front();
}

/// Expects `file` to be left as it is, with nothing said.
void expectLeftAsItIs(json file) {
    const json before = file;
    EXPECT_TRUE(problemsOfTranslating(file).empty()) << before.dump();
    EXPECT_EQ(file, before);
}

/// @return Whether translating `file` found a setting of an earlier version in it.
bool foundEarlierIn(json file) {
    OldRunSettings translator(file);
    translator.translate();
    return translator.foundEarlierSettings();
}

/// @return The file that asks for `action` and for `runs` runs in the way of earlier versions.
json fileAsking(const json& action, const json& runs) { return json{{"program", {{"what_to_do_with_this_file", action}, {"number_of_runs", runs}}}}; }

/// @return The file that asks for `action`, with the number of runs of today in its brackets.
json fileAskingAs(const json& action) { return json{{"program", {{"what_to_do_with_this_file", action}}}}; }

/// @return The file with `value` as the setting `name` of the section `section`.
json fileGiving(const std::string& section, const std::string& name, const json& value) { return json{{section, {{name, value}}}}; }

const std::string kSerieSwitch = "write_serie_dat_and_history_dat";                       ///< The earlier switch of the Serie.dat and History.dat files.
const std::string kSerieEvery = "write_serie_dat_and_history_dat_every_this_many_time_steps"; ///< Their number, which is now the whole setting.
const std::string kCheckSwitch = "print_conservation_checks_to_terminal";                    ///< The earlier switch of the conservation checks.
const std::string kCheckNumber = "conservation_check_every_this_many_time_steps";            ///< The number that went with it.
const std::string kCheckNow = "print_conservation_checks_to_terminal_every_this_many_time_steps"; ///< The setting that took the place of both.

}  // namespace

/// The number of runs goes in brackets after the actions that make or rehearse runs, and the earlier setting is gone.
TEST(OldRunSettingsTest, TheNumberOfRunsGoesInBracketsAfterTheActionsThatMakeOrRehearseRuns) {
    for (const char* action : {"run", "check_settings"})
        EXPECT_EQ(translated(fileAsking(action, 8)), fileAskingAs(std::string(action) + "(8)")) << action;
}

/// The earlier actions "check" and "measure_speed" are "check_settings" now, in whatever case, with the number of runs in brackets that follows them kept.
TEST(OldRunSettingsTest, TheEarlierActionsCheckAndMeasureSpeedAreCheckSettings) {
    for (const char* earlier : {"check", "measure_speed", "Check", "MEASURE_SPEED"}) {
        EXPECT_EQ(translated(fileAskingAs(earlier)), fileAskingAs("check_settings")) << earlier;
        EXPECT_EQ(translated(fileAskingAs(std::string(earlier) + "(3)")), fileAskingAs("check_settings(3)")) << earlier;
    }
}

/// The number of runs that an earlier file gave beside an earlier action goes in brackets after the new name; a number of 1 is dropped.
TEST(OldRunSettingsTest, TheNumberOfRunsBesideAnEarlierActionGoesAfterTheNewName) {
    EXPECT_EQ(translated(fileAsking("measure_speed", 8)), fileAskingAs("check_settings(8)"));
    EXPECT_EQ(translated(fileAsking("check", 3)), fileAskingAs("check_settings(3)"));
    EXPECT_EQ(translated(fileAsking("check", 1)), fileAskingAs("check_settings"));
}

/// An earlier action that already has its number in brackets and beside it the earlier number of runs is refused as before: the file gives the number twice.
TEST(OldRunSettingsTest, AnEarlierActionWithTheNumberInBothPlacesIsRefused) {
    EXPECT_TRUE(says(theOneProblemOf(fileAsking("measure_speed(3)", 8)), "also a number of runs in brackets after program.what_to_do_with_this_file"));
}

/// A file that gives an earlier action was written for an earlier version, which the loader needs to know; a file that gives today's action was not.
TEST(OldRunSettingsTest, AFileThatGivesAnEarlierActionWasWrittenForAnEarlierVersion) {
    EXPECT_TRUE(foundEarlierIn(fileAskingAs("check")));
    EXPECT_TRUE(foundEarlierIn(fileAskingAs("measure_speed(8)")));
    EXPECT_FALSE(foundEarlierIn(fileAskingAs("check_settings")));
}

/// The action is kept as it was typed, in whatever case, with the brackets after it.
TEST(OldRunSettingsTest, TheActionIsKeptAsTypedWithTheNumberInBrackets) {
    EXPECT_EQ(translated(fileAsking("Run", 3)), fileAskingAs("Run(3)"));
    EXPECT_EQ(translated(fileAsking("CHECK_SETTINGS", 12)), fileAskingAs("CHECK_SETTINGS(12)"));
}

/// An action that makes no runs has no use for the number, so it is dropped and the action is left as it is.
TEST(OldRunSettingsTest, ANumberOfRunsIsDroppedForTheActionThatMakesNone) {
    EXPECT_EQ(translated(fileAsking("find_largest_grid", 8)), fileAskingAs("find_largest_grid"));
}

/// One run was what a file that gave no number made, so a number of 1 is dropped, and no action is made up for it.
TEST(OldRunSettingsTest, ANumberOfRunsOfOneIsDropped) {
    EXPECT_EQ(translated(fileAsking("check_settings", 1)), fileAskingAs("check_settings"));
    EXPECT_EQ(translated(json{{"program", {{"number_of_runs", 1}}}}), json({{"program", json::object()}}));
}

/// A file that gives a number of runs and no action asked for run, which was the default, so it now asks for run with the number in brackets.
TEST(OldRunSettingsTest, AFileThatGivesNoActionAsksForRunWithTheNumber) {
    EXPECT_EQ(translated(json{{"program", {{"number_of_runs", 8}}}}), fileAskingAs("run(8)"));
}

/// A number of runs that is no whole number of at least 1 cannot be carried over, and the sentence names the setting, what the file gives, and where the number is now.
TEST(OldRunSettingsTest, ANumberOfRunsThatIsNoWholeNumberOfAtLeastOneIsAProblem) {
    for (const json& wrong : {json(0), json(-3), json(2.5), json("8"), json(true), json(false), json::array({8}), json(3e10)}) {
        SCOPED_TRACE(wrong.dump());
        const std::string problem = theOneProblemOf(fileAsking("run", wrong));
        EXPECT_TRUE(says(problem, "program.number_of_runs must be a whole number of at least 1, but the file gives " + wrong.dump())) << problem;
        EXPECT_TRUE(says(problem, "It is now the number in brackets after program.what_to_do_with_this_file, as in run(8).")) << problem;
    }
}

/// A file that gives the number in two ways is refused for it, and keeps the action as it gave it.
TEST(OldRunSettingsTest, ANumberOfRunsBesideANumberInBracketsIsAProblem) {
    json file = fileAsking("run(3)", 4);
    const std::vector<std::string> problems = problemsOfTranslating(file);
    ASSERT_EQ(problems.size(), 1u);
    EXPECT_TRUE(says(problems.front(), "also a number of runs in brackets after program.what_to_do_with_this_file")) << problems.front();
    EXPECT_EQ(file, fileAskingAs("run(3)"));
}

/// An action that is no text is the loader's to refuse, so the number goes without a word.
TEST(OldRunSettingsTest, AnActionThatIsNoTextLosesTheNumberAndIsLeftForTheLoaderToRefuse) {
    EXPECT_EQ(translated(fileAsking(3, 8)), fileAskingAs(3));
}

/// A list of the GPUs of the runs that go at the same time is the list of the GPUs to use.
TEST(OldRunSettingsTest, TheGpusOfTheRunsBecomeTheGpusToUse) {
    EXPECT_EQ(translated(fileGiving("program", "gpu_of_each_run_at_the_same_time", json::array({0, 1}))), fileGiving("program", "use_gpus", json::array({0, 1})));
}

/// A list of the GPUs of the engines of a measurement is the list of the GPUs to use, which is now in program, and the rest of lyapunov_exponents stays.
TEST(OldRunSettingsTest, TheGpusOfTheEnginesBecomeTheGpusToUseAndTheRestOfTheMeasurementStays) {
    json file = json{{"lyapunov_exponents", {{"gpu_of_each_engine", json::array({1, 0})}, {"time_steps_per_interval", 5}}}};
    const json expected = json{{"program", {{"use_gpus", json::array({1, 0})}}}, {"lyapunov_exponents", {{"time_steps_per_interval", 5}}}};
    EXPECT_EQ(translated(file), expected);
}

/// A list that is null was no list, so it is removed and no list of GPUs to use is made.
TEST(OldRunSettingsTest, AnEarlierListThatIsNullIsRemovedAndMakesNoList) {
    const json file = json{{"program", {{"gpu_of_each_run_at_the_same_time", nullptr}}}, {"lyapunov_exponents", {{"gpu_of_each_engine", nullptr}}}};
    EXPECT_EQ(translated(file), (json{{"program", json::object()}, {"lyapunov_exponents", json::object()}}));
}

/// The two lists were two ways to use several GPUs for a measurement, which do not combine, so a file that gives both is refused, and the sentence names both.
TEST(OldRunSettingsTest, BothEarlierListsAreAProblemNamingBoth) {
    const json file = json{{"program", {{"gpu_of_each_run_at_the_same_time", json::array({0})}}}, {"lyapunov_exponents", {{"gpu_of_each_engine", json::array({1})}}}};
    const std::string problem = theOneProblemOf(file);
    EXPECT_TRUE(says(problem, "program.gpu_of_each_run_at_the_same_time and lyapunov_exponents.gpu_of_each_engine, which are now one setting, program.use_gpus")) << problem;
}

/// An earlier list beside the list of today is refused for it, and the list of today is left as it is.
TEST(OldRunSettingsTest, AnEarlierListBesideTheGpusToUseIsAProblem) {
    json file = json{{"program", {{"use_gpus", json::array({0})}, {"gpu_of_each_run_at_the_same_time", json::array({0, 1})}}}};
    const std::vector<std::string> problems = problemsOfTranslating(file);
    ASSERT_EQ(problems.size(), 1u);
    EXPECT_TRUE(says(problems.front(), "program.use_gpus and also program.gpu_of_each_run_at_the_same_time, which it took the place of")) << problems.front();
    EXPECT_EQ(file, fileGiving("program", "use_gpus", json::array({0})));
}

/// A list of GPUs to use that is null gives none, so an earlier list takes its place.
TEST(OldRunSettingsTest, AnEarlierListFillsTheGpusToUseThatAreNull) {
    const json file = json{{"program", {{"use_gpus", nullptr}, {"gpu_of_each_run_at_the_same_time", json::array({0, 1})}}}};
    EXPECT_EQ(translated(file), fileGiving("program", "use_gpus", json::array({0, 1})));
}

/// @return A file with the settings of two fields in the gpu sections, each of which gives the GPU of its field and the algorithm that solves it, and the earlier setting `earlier` of `section` as `value`.
json fileThatPlacesFieldsAnd(const std::string& section, const std::string& earlier, const json& value) {
    const std::string place = "gpu_index_that_holds_and_solves_this_field";
    const std::string algorithm = "use_thomas_algorithm_instead_of_eigendecomposition_along_y";
    return json{{"gpu", {{"temperature", {{place, 0}, {algorithm, true}}}, {"velocity", {{"x", {{place, 1}, {algorithm, false}}}}}}}, {section, {{earlier, value}}}};
}

/// @return The gpu sections of fileThatPlacesFieldsAnd() with the places of the fields taken out and the algorithms left.
json theGpuSectionsWithoutThePlaces() {
    const std::string algorithm = "use_thomas_algorithm_instead_of_eigendecomposition_along_y";
    return json{{"temperature", {{algorithm, true}}}, {"velocity", {{"x", {{algorithm, false}}}}}};
}

/// A file that listed the GPUs of its runs or of its engines put a complete solver on each, so the places of the fields, which earlier versions ignored there, go with the list, and the rest of the gpu sections stays.
TEST(OldRunSettingsTest, TheFieldPlacementsGoWithAnEarlierListOfGpus) {
    const json runs = translated(fileThatPlacesFieldsAnd("program", "gpu_of_each_run_at_the_same_time", json::array({0, 1})));
    EXPECT_EQ(runs.at("gpu"), theGpuSectionsWithoutThePlaces());
    EXPECT_EQ(runs.at("program"), (json{{"use_gpus", json::array({0, 1})}}));
    const json engines = translated(fileThatPlacesFieldsAnd("lyapunov_exponents", "gpu_of_each_engine", json::array({0, 1})));
    EXPECT_EQ(engines.at("gpu"), theGpuSectionsWithoutThePlaces());
    EXPECT_EQ(engines.at("program"), (json{{"use_gpus", json::array({0, 1})}}));
}

/// Where no list is carried over, the file's places for its fields are left as they are: a list that is null was no list, and a file that is refused is refused as it was written.
TEST(OldRunSettingsTest, TheFieldPlacementsStayWhereNoListIsCarriedOver) {
    expectLeftAsItIs(fileThatPlacesFieldsAnd("program", "use_gpus", json::array({0, 1})));
    json nullList = fileThatPlacesFieldsAnd("program", "gpu_of_each_run_at_the_same_time", nullptr);
    EXPECT_EQ(translated(nullList).at("gpu"), fileThatPlacesFieldsAnd("program", "use_gpus", nullptr).at("gpu"));
    json beside = fileThatPlacesFieldsAnd("program", "use_gpus", json::array({0}));
    beside["program"]["gpu_of_each_run_at_the_same_time"] = json::array({0, 1});
    const json before = beside;
    EXPECT_EQ(problemsOfTranslating(beside).size(), 1u);
    EXPECT_EQ(beside.at("gpu"), before.at("gpu"));
}

/// A switch that was off is false in the setting that took its place, whatever number it was given.
TEST(OldRunSettingsTest, ASwitchThatWasOffIsFalseWhateverNumberWentWithIt) {
    EXPECT_EQ(translated(json{{"output", {{kSerieSwitch, false}, {kSerieEvery, 5}}}}), fileGiving("output", kSerieEvery, false));
    EXPECT_EQ(translated(json{{"diagnostics", {{kCheckSwitch, false}, {kCheckNumber, 7}}}}), fileGiving("output", kCheckNow, false));
}

/// A switch that was on gives its number, or 1 where the file gave none: the number that the original used.
TEST(OldRunSettingsTest, ASwitchThatWasOnGivesItsNumberOrOne) {
    EXPECT_EQ(translated(json{{"output", {{kSerieSwitch, true}, {kSerieEvery, 5}}}}), fileGiving("output", kSerieEvery, 5));
    EXPECT_EQ(translated(fileGiving("output", kSerieSwitch, true)), fileGiving("output", kSerieEvery, 1));
    EXPECT_EQ(translated(json{{"diagnostics", {{kCheckSwitch, true}, {kCheckNumber, 10}}}}), fileGiving("output", kCheckNow, 10));
    EXPECT_EQ(translated(fileGiving("diagnostics", kCheckSwitch, true)), fileGiving("output", kCheckNow, 1));
}

/// A switch that was off and given alone is false, as the setting that took its place.
TEST(OldRunSettingsTest, ASwitchGivenAloneAndOffIsFalse) {
    EXPECT_EQ(translated(fileGiving("diagnostics", kCheckSwitch, false)), fileGiving("output", kCheckNow, false));
}

/// A number that went with no switch kept its name for the Serie.dat and History.dat files, which were on, so it stays; the conservation checks were off, so it was of no use and goes, and the section diagnostics that it leaves empty goes with it.
TEST(OldRunSettingsTest, ANumberGivenWithNoSwitchStaysWhereItKeptItsNameAndGoesWhereItDidNot) {
    expectLeftAsItIs(fileGiving("output", kSerieEvery, 5));
    EXPECT_EQ(translated(fileGiving("diagnostics", kCheckNumber, 10)), json::object());
}

/// A switch that is neither true nor false cannot be carried over, and the sentence names it and the setting that took its place.
TEST(OldRunSettingsTest, ASwitchThatIsNeitherTrueNorFalseIsAProblem) {
    for (const json& wrong : {json("yes"), json(1), json(0), json::array({true})}) {
        SCOPED_TRACE(wrong.dump());
        const std::string problem = theOneProblemOf(fileGiving("diagnostics", kCheckSwitch, wrong));
        EXPECT_TRUE(says(problem, "diagnostics." + kCheckSwitch + " must be true or false, but the file gives " + wrong.dump())) << problem;
        EXPECT_TRUE(says(problem, "It is now part of output." + kCheckNow + ", which is false or a whole number of at least 1.")) << problem;
    }
}

/// A switch that is on beside a number that is 0, which is false, contradicts itself, and is refused for it with the 0 in the sentence.
TEST(OldRunSettingsTest, ASwitchOnBesideANumberThatIsZeroIsAProblemToo) {
    const std::string problem = theOneProblemOf(json{{"diagnostics", {{kCheckSwitch, true}, {kCheckNumber, 0}}}});
    EXPECT_TRUE(says(problem, "diagnostics." + kCheckSwitch + " is true and diagnostics." + kCheckNumber + " is 0, which contradict one another")) << problem;
}

/// A switch that is on beside a number that is false contradicts itself, and is refused for it.
TEST(OldRunSettingsTest, ASwitchOnBesideANumberThatIsFalseIsAProblem) {
    const std::string problem = theOneProblemOf(json{{"diagnostics", {{kCheckSwitch, true}, {kCheckNumber, false}}}});
    EXPECT_TRUE(says(problem, "diagnostics." + kCheckSwitch + " is true and diagnostics." + kCheckNumber + " is false, which contradict one another")) << problem;
}

/// A switch of an earlier version beside the setting that took its place is refused for it, naming the new setting.
TEST(OldRunSettingsTest, AnEarlierSwitchBesideTheSettingThatTookItsPlaceIsAProblem) {
    const std::string problem = theOneProblemOf(json{{"diagnostics", {{kCheckSwitch, true}, {kCheckNow, 5}}}});
    EXPECT_TRUE(says(problem, "output." + kCheckNow + " and also a setting of earlier versions that it took the place of")) << problem;
}

/// The setting of the conservation checks, which was the one setting of the section diagnostics, is carried over to output from there, whatever it holds.
TEST(OldRunSettingsTest, ASettingThatMovedToAnotherSectionIsCarriedOverWhateverItHolds) {
    for (const json& value : {json(false), json(1), json(5)}) EXPECT_EQ(translated(fileGiving("diagnostics", kCheckNow, value)), fileGiving("output", kCheckNow, value)) << value.dump();
}

/// A moved setting that the file gives in the section that it left and in the section that it is in is refused, and the sentence names both.
TEST(OldRunSettingsTest, AMovedSettingGivenInBothSectionsIsAProblemThatNamesBoth) {
    const std::string problem = theOneProblemOf(json{{"diagnostics", {{kCheckNow, 5}}}, {"output", {{kCheckNow, 7}}}});
    EXPECT_TRUE(says(problem, "The file gives output." + kCheckNow + " and also diagnostics." + kCheckNow)) << problem;
}

/// The section diagnostics is dropped where nothing else is left in it, and stays where something is, for the loader to name.
TEST(OldRunSettingsTest, TheRetiredSectionIsDroppedOnlyWhereItIsEmpty) {
    const json expected = json{{"diagnostics", {{"another", 1}}}, {"output", {{kCheckNow, 5}}}};
    EXPECT_EQ(translated(json{{"diagnostics", {{kCheckNow, 5}, {"another", 1}}}}), expected);
}

/// The values of the settings of today, 0 among them, are left as they are for the loader, which reads 0 as false.
TEST(OldRunSettingsTest, TheValuesOfTheSettingsOfTodayAreLeftForTheLoader) {
    expectLeftAsItIs(fileGiving("output", "write_tecplot_field_snapshots_every_this_many_time_steps", 100));
    expectLeftAsItIs(fileGiving("output", "write_tecplot_field_snapshots_every_this_many_time_steps", 0));
    expectLeftAsItIs(fileGiving("numerics", "stop_early_when_largest_residual_is_below", 1e-6));
    expectLeftAsItIs(fileGiving("numerics", "stop_early_when_largest_residual_is_below", 0.0));
    expectLeftAsItIs(fileGiving("numerics", "stop_early_when_largest_residual_is_below", "0"));
    expectLeftAsItIs(fileGiving("output", kSerieEvery, 0));
    expectLeftAsItIs(fileGiving("restart", "write_checkpoint_every_this_many_time_steps", 0));
}

/// A file that gives none of the earlier settings is left as it is, and so is anything that is no file of sections.
TEST(OldRunSettingsTest, AFileThatGivesNoEarlierSettingIsLeftAsItIs) {
    expectLeftAsItIs(json::object());
    expectLeftAsItIs(json{{"program", {{"what_to_do_with_this_file", "run(8)"}, {"use_gpus", json::array({0, 1})}}}, {"numerics", {{"total_time", 3}}}});
    for (const json& notAFile : {json::array({1}), json("text"), json(3), json(nullptr)}) expectLeftAsItIs(notAFile);
}

/// A section that is not a section holds no earlier setting, so it is left as it is.
TEST(OldRunSettingsTest, ASectionThatIsNoSectionIsLeftAsItIs) {
    expectLeftAsItIs(json{{"program", "run"}, {"output", 3}, {"diagnostics", json::array()}, {"lyapunov_exponents", nullptr}});
}

/// The run settings that the shipped example files of earlier versions gave, explicit defaults among them, become the settings of today, with nothing in the file that says what it did not say before.
TEST(OldRunSettingsTest, TheRunSettingsOfTheEarlierExampleFilesBecomeTheSettingsOfToday) {
    json file = json{{"program", {{"what_to_do_with_this_file", "run"}, {"number_of_runs", 1}, {"gpu_of_each_run_at_the_same_time", nullptr}}},
                     {"output", {{kSerieSwitch, true}, {kSerieEvery, 1}, {"write_tecplot_field_snapshots_every_this_many_time_steps", 0}}},
                     {"diagnostics", {{kCheckSwitch, false}, {kCheckNumber, 1}}},
                     {"numerics", {{"stop_early_when_largest_residual_is_below", 1e-6}}},
                     {"lyapunov_exponents", {{"gpu_of_each_engine", nullptr}}}};
    const json expected = json{{"program", {{"what_to_do_with_this_file", "run"}}},
                               {"output", {{kSerieEvery, 1}, {"write_tecplot_field_snapshots_every_this_many_time_steps", 0}, {kCheckNow, false}}},
                               {"numerics", {{"stop_early_when_largest_residual_is_below", 1e-6}}},
                               {"lyapunov_exponents", json::object()}};
    EXPECT_EQ(translated(file), expected);
}

/// What is written in the settings of today is not an earlier setting, so a translated file translates to itself.
/// Each setting of earlier versions that the file gives, even as null, is noted, so that the loader knows the file is one of theirs.
TEST(OldRunSettingsTest, EachSettingOfEarlierVersionsThatTheFileGivesIsNoted) {
    EXPECT_TRUE(foundEarlierIn(fileGiving("program", "number_of_runs", 1)));
    EXPECT_TRUE(foundEarlierIn(fileGiving("program", "gpu_of_each_run_at_the_same_time", json())));
    EXPECT_TRUE(foundEarlierIn(fileGiving("lyapunov_exponents", "gpu_of_each_engine", json::array({0}))));
    EXPECT_TRUE(foundEarlierIn(fileGiving("output", kSerieSwitch, false)));
    EXPECT_TRUE(foundEarlierIn(fileGiving("diagnostics", kCheckSwitch, true)));
    EXPECT_TRUE(foundEarlierIn(fileGiving("diagnostics", kCheckNumber, 3)));
    EXPECT_TRUE(foundEarlierIn(fileGiving("diagnostics", kCheckNow, false)));
}

/// The settings of today are not noted, among them the number of the Serie.dat files, which kept its name, and a 0, which a file of today may give.
TEST(OldRunSettingsTest, TheSettingsOfTodayAreNotNotedAsThoseOfEarlierVersions) {
    EXPECT_FALSE(foundEarlierIn(json::object()));
    EXPECT_FALSE(foundEarlierIn(fileGiving("output", kSerieEvery, 3)));
    EXPECT_FALSE(foundEarlierIn(fileGiving("output", kCheckNow, false)));
    EXPECT_FALSE(foundEarlierIn(fileGiving("output", "write_tecplot_field_snapshots_every_this_many_time_steps", 0)));
    EXPECT_FALSE(foundEarlierIn(fileAskingAs("run(8)")));
    EXPECT_FALSE(foundEarlierIn(fileGiving("program", "use_gpus", json::array({0, 1}))));
}

TEST(OldRunSettingsTest, ATranslatedFileIsTranslatedToItself) {
    json file = json{{"program", {{"number_of_runs", 4}, {"gpu_of_each_run_at_the_same_time", json::array({0, 1})}}}, {"output", {{kSerieSwitch, false}}}};
    const json once = translated(file);
    EXPECT_EQ(translated(once), once);
}
