/**
 * @file RangeSettingsTest.cpp
 * @brief GoogleTest verification, without a GPU, of the constants of the physics that a file may give as a range, "range(start, stop, step)", in place of a number: which settings take
 * one, how the loader reads it, what it refuses and says, how it reads back, and what the documentation tells a person who has never met the notation.
 *
 * The notation itself is tested in ValueRangeTest.cpp and the loops over several ranges in SweepTest.cpp. The runs that a file with ranges makes are tested in SweepRunsTest.cpp.
 */
#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "common/TextChecks.h"
#include "common/ThrownErrors.h"
#include "config/SimulationConfig.h"
#include "config/SimulationConfigSchema.h"
#include "setup/StartingValueConfigs.h"
#include "src/third_party/json.hpp"

namespace {

using config_schema::findSetting;
using config_schema::Setting;
using config_schema::ValueKind;
using nlohmann::json;
using starting_value_configs::configWith;
using starting_value_configs::sectionText;
using test_errors::runtimeErrorOf;
using test_text::contains;
using test_text::flat;

/// @return The text of the small configuration of StartingValueConfigs.h with `sections`, in which each setting of the physics that `physics` names has the value that `physics` gives.
std::string textWith(const json& physics, const std::vector<std::string>& sections) {
    json document = json::parse(configWith(sections, "double"));
    for (const auto& [name, value] : physics.items()) document["physics"][name] = value;
    return document.dump();
}

/// @return What loading the text that `textWith(physics, sections)` makes says is wrong with it, or an empty string if it loads.
std::string problemsWith(const json& physics, const std::vector<std::string>& sections) {
    return runtimeErrorOf([&] { SimulationConfig::loadFromText(textWith(physics, sections), "the test"); });
}

/// @return The configuration that loading the text that `textWith(physics, {})` makes gives.
SimulationConfig loadedWith(const json& physics) { return SimulationConfig::loadFromText(textWith(physics, {}), "the test"); }

/// @return The setting `section`.`name`, which the table must have.
const Setting& settingOf(const std::string& section, const std::string& name) {
    const Setting* setting = findSetting(section, name);
    EXPECT_NE(setting, nullptr) << section << "." << name;
    return *setting;
}

/// @return The configuration of three ranges, grashof of 2 values, prandtl of 3 and hartmann of 2, which make 12 points.
SimulationConfig threeRanges() {
    return loadedWith({{"grashof", "range(1000, 3000, 1000)"}, {"prandtl", "range(0.01, 0.04, 0.01)"}, {"hartmann", "range(100, 300, 100)"}});
}

/// @return The description of the physics section, with its white space as one space.
std::string physicsDescription() { return flat(config_schema::findSection("physics")->description); }

/// @return The text of the range that the documentation of the constant `name` gives as its example.
std::string exampleRangeOf(const std::string& name) {
    const std::string details = flat(settingOf("physics", name).details);
    const std::string lead = "For example, \"" + name + "\": \"";
    const size_t at = details.find(lead);
    EXPECT_NE(at, std::string::npos) << details;
    return at == std::string::npos ? "" : details.substr(at + lead.size(), details.find('"', at + lead.size()) - at - lead.size());
}

} // namespace

// ------------------------------------------------------------------------------------------------------------------
// Which settings take a range
// ------------------------------------------------------------------------------------------------------------------

TEST(RangeSettingsTest, GrashofPrandtlAndHartmannTakeANumberOrARangeAndTheShapeOfTheCavityTakesANumber) {
    for (const char* name : {"grashof", "prandtl", "hartmann"}) EXPECT_EQ(settingOf("physics", name).kind, ValueKind::NumberOrRange) << name;
    for (const char* name : {"aspect_ratio", "width_ratio"}) EXPECT_EQ(settingOf("physics", name).kind, ValueKind::RealNumber) << name;
}

TEST(RangeSettingsTest, AFileThatGivesNumbersLoopsOverNothingAndHasOnePoint) {
    const SimulationConfig config = loadedWith(json::object());
    EXPECT_TRUE(config.sweep.axes().empty());
    EXPECT_EQ(config.sweep.points(), 1u);
    EXPECT_EQ(config.totalRuns(), 1u);
    EXPECT_EQ(config.grashof, 1000.0);
}

TEST(RangeSettingsTest, ARangeIsLoopedOverAndTheConstantHoldsItsFirstNumberUntilARunIsMade) {
    const SimulationConfig config = loadedWith({{"grashof", "range(1000, 3000, 1000)"}});
    ASSERT_EQ(config.sweep.axes().size(), 1u);
    EXPECT_EQ(config.sweep.axes().front().setting, "physics.grashof");
    EXPECT_EQ(config.sweep.axes().front().range.size(), 2u);
    EXPECT_EQ(config.grashof, 1000.0);
    EXPECT_EQ(config.sweep.points(), 2u);
}

TEST(RangeSettingsTest, ARangeThatTheFileWritesWithoutSpacesIsTheSameRange) {
    const SimulationConfig config = loadedWith({{"hartmann", "RANGE(100,400,100)"}});
    ASSERT_NE(config.sweep.find("physics.hartmann"), nullptr);
    EXPECT_EQ(config.sweep.find("physics.hartmann")->text(), "range(100, 400, 100)");
    EXPECT_EQ(config.sweep.find("physics.hartmann")->size(), 3u);
}

TEST(RangeSettingsTest, ARangeOfOneNumberIsARangeAndLoopsOverThatNumber) {
    const SimulationConfig config = loadedWith({{"prandtl", "range(0.7, 1, 1)"}});
    ASSERT_NE(config.sweep.find("physics.prandtl"), nullptr);
    EXPECT_EQ(config.sweep.points(), 1u);
    EXPECT_EQ(config.prandtl, 0.7);
}

TEST(RangeSettingsTest, ANumberInPlaceOfARangeIsNotLoopedOverEvenInAFileWithRangesElsewhere) {
    const SimulationConfig config = loadedWith({{"grashof", "range(1000, 3000, 1000)"}, {"prandtl", 0.7}});
    EXPECT_EQ(config.sweep.find("physics.prandtl"), nullptr);
    EXPECT_NE(config.sweep.find("physics.grashof"), nullptr);
    for (size_t point = 0; point < config.sweep.points(); ++point) EXPECT_EQ(config_schema::atSweepPoint(config, point).prandtl, 0.7);
}

// ------------------------------------------------------------------------------------------------------------------
// The loops
// ------------------------------------------------------------------------------------------------------------------

TEST(RangeSettingsTest, ThreeRangesMakeATripleLoopWhosePointsAreTheProductOfTheirCounts) {
    const SimulationConfig config = threeRanges();
    EXPECT_EQ(config.sweep.points(), 2u * 3u * 2u);
    EXPECT_EQ(config.totalRuns(), 12u);
}

TEST(RangeSettingsTest, TheLoopsAreNestedInTheOrderOfTheSettingsNotOfTheFileSoHartmannChangesFastest) {
    const SimulationConfig config = loadedWith({{"hartmann", "range(100, 300, 100)"}, {"prandtl", "range(0.01, 0.04, 0.01)"}, {"grashof", "range(1000, 3000, 1000)"}});
    ASSERT_EQ(config.sweep.axes().size(), 3u);
    EXPECT_EQ(config.sweep.axes()[0].setting, "physics.grashof");
    EXPECT_EQ(config.sweep.axes()[1].setting, "physics.prandtl");
    EXPECT_EQ(config.sweep.axes()[2].setting, "physics.hartmann");
}

TEST(RangeSettingsTest, TheConstantsAtAPointAreThoseOfItsPlaceInTheLoops) {
    const SimulationConfig config = threeRanges();
    const SimulationConfig sixth = config_schema::atSweepPoint(config, 5);
    EXPECT_EQ(sixth.grashof, 1000.0);
    EXPECT_EQ(sixth.prandtl, 0.03);
    EXPECT_EQ(sixth.hartmann, 200.0);
    EXPECT_EQ(sixth.sweepPoint, 6);
    const SimulationConfig last = config_schema::atSweepPoint(config, 11);
    EXPECT_EQ(last.grashof, 2000.0);
    EXPECT_EQ(last.prandtl, 0.03);
    EXPECT_EQ(last.hartmann, 200.0);
}

TEST(RangeSettingsTest, AtAPointOnlyTheConstantsAndThePointChangeAndTheConfigurationOfTheFileIsLeftAlone) {
    const SimulationConfig config = threeRanges();
    const SimulationConfig second = config_schema::atSweepPoint(config, 1);
    EXPECT_EQ(second.gridIntervals.x, config.gridIntervals.x);
    EXPECT_EQ(second.runDuration, config.runDuration);
    EXPECT_EQ(second.aspectRatio, config.aspectRatio);
    EXPECT_EQ(config.sweepPoint, 1);
    EXPECT_EQ(config.hartmann, 100.0);
}

TEST(RangeSettingsTest, APointThatTheLoopsDoNotHaveIsRefused) {
    EXPECT_THROW(config_schema::atSweepPoint(threeRanges(), 12), std::out_of_range);
}

TEST(RangeSettingsTest, TheRunsAreTheStartsAtEachPointSoAFileMakesTheirProductWithTheNumberOfPoints) {
    SimulationConfig config = threeRanges();
    config.numberOfRuns = 5;
    EXPECT_EQ(config.totalRuns(), 60u);
}

// ------------------------------------------------------------------------------------------------------------------
// Reading back
// ------------------------------------------------------------------------------------------------------------------

TEST(RangeSettingsTest, ARangeReadsBackAsItsTextAndANumberAsANumber) {
    const SimulationConfig config = loadedWith({{"grashof", "range(1000,3000,1000)"}, {"prandtl", 0.7}});
    EXPECT_EQ(settingOf("physics", "grashof").valueOf(config), json("range(1000, 3000, 1000)"));
    EXPECT_EQ(settingOf("physics", "prandtl").valueOf(config), json(0.7));
    EXPECT_EQ(settingOf("physics", "hartmann").valueOf(config), json(10.0));
}

TEST(RangeSettingsTest, TheResolvedSettingsShowARangeAsTheFileGaveIt) {
    const config_schema::LoadedConfig loadedConfig = config_schema::loadConfig(textWith({{"grashof", "range(1000, 3000, 1000)"}}, {}), "the test");
    const std::string rendered = config_schema::renderResolvedSettings(loadedConfig);
    EXPECT_TRUE(contains(rendered, "range(1000, 3000, 1000)")) << rendered;
}

// ------------------------------------------------------------------------------------------------------------------
// What is refused
// ------------------------------------------------------------------------------------------------------------------

TEST(RangeSettingsTest, ARangeThatIsWrongIsRefusedByNamingTheSettingAndWhatIsWrong) {
    const std::string two = problemsWith({{"grashof", "range(1000, 3000)"}}, {});
    EXPECT_TRUE(contains(two, "physics.grashof: range(start, stop, step) takes three numbers, but \"range(1000, 3000)\" gives 2.")) << two;
    const std::string none = problemsWith({{"prandtl", "range(1, 0.5, 0.1)"}}, {});
    EXPECT_TRUE(contains(none, "physics.prandtl: range(1, 0.5, 0.1) has no values: it counts up from 1 and 0.5 is below it; give a negative step to count down.")) << none;
    const std::string zero = problemsWith({{"hartmann", "range(1, 10, 0)"}}, {});
    EXPECT_TRUE(contains(zero, "physics.hartmann: range(1, 10, 0): the step must not be 0")) << zero;
}

TEST(RangeSettingsTest, ATextThatIsNeitherANumberNorARangeIsRefusedAndSaysHowARangeIsWritten) {
    const std::string message = problemsWith({{"grashof", "many"}}, {});
    EXPECT_TRUE(contains(message, "physics.grashof must be a number, but the file gives \"many\" (text). A range, to run at many values, is written \"range(start, stop, step)\" in quotes.")) << message;
    EXPECT_TRUE(contains(problemsWith({{"prandtl", "0.054"}}, {}), "physics.prandtl must be a number, but the file gives \"0.054\" (text).")) << "a number in quotes is text";
}

TEST(RangeSettingsTest, AnythingThatIsNeitherANumberNorTextIsRefusedAndSaysWhatTheFileGave) {
    const std::string message = problemsWith({{"grashof", true}}, {});
    EXPECT_TRUE(contains(message, "physics.grashof must be a number, but the file gives true (true or false). A range, to run at many values, is written \"range(start, stop, step)\" in quotes.")) << message;
    EXPECT_TRUE(contains(problemsWith({{"hartmann", json::array({1, 2})}}, {}), "physics.hartmann must be a number, but the file gives [1,2] (a list).")) << problemsWith({{"hartmann", json::array({1, 2})}}, {});
    EXPECT_TRUE(contains(problemsWith({{"prandtl", nullptr}}, {}), "physics.prandtl")) << "a constant of the flow is never null";
}

TEST(RangeSettingsTest, ARangeWhoseFirstOrLastNumberIsNotAllowedIsRefusedAndSaysWhichAndWhy) {
    const std::string first = problemsWith({{"grashof", "range(0, 3, 1)"}}, {});
    EXPECT_TRUE(contains(first, "physics.grashof, the first number of range(0, 3, 1), must be greater than 0, but the file gives 0.")) << first;
    const std::string last = problemsWith({{"grashof", "range(3, -1, -1)"}}, {});
    EXPECT_TRUE(contains(last, "physics.grashof, the last number of range(3, -1, -1), must be greater than 0, but the file gives 0.")) << last;
    const std::string both = problemsWith({{"hartmann", "range(-1, -4, -1)"}}, {});
    EXPECT_TRUE(contains(both, "the first number of range(-1, -4, -1)")) << both;
    EXPECT_TRUE(contains(both, "the last number of range(-1, -4, -1)")) << both;
}

TEST(RangeSettingsTest, ANumberThatTheSettingDoesNotAllowIsStillRefusedAsItAlwaysWas) {
    const std::string message = problemsWith({{"grashof", -5}}, {});
    EXPECT_TRUE(contains(message, "physics.grashof must be greater than 0, but the file gives -5.")) << message;
    EXPECT_EQ(problemsWith({{"hartmann", 0}}, {}), "") << "0 is a Hartmann number";
}

TEST(RangeSettingsTest, TheShapeOfTheCavityTakesNoRange) {
    for (const char* name : {"aspect_ratio", "width_ratio"}) {
        const std::string message = problemsWith({{name, "range(1, 2, 1)"}}, {});
        EXPECT_TRUE(contains(message, std::string("physics.") + name + " must be a number, but the file gives \"range(1, 2, 1)\" (text).")) << message;
    }
}

TEST(RangeSettingsTest, ARangeOfNumbersThatIncludesZeroIsAllowedForTheHartmannNumber) {
    EXPECT_EQ(problemsWith({{"hartmann", "range(0, 300, 100)"}}, {}), "");
    EXPECT_EQ(problemsWith({{"hartmann", "range(300, -100, -100)"}}, {}), "");
}

TEST(RangeSettingsTest, DividingTheScaleOfGravityByAHartmannNumberThatARangeLetsBeZeroIsRefused) {
    const std::string message = problemsWith({{"hartmann", "range(0, 300, 100)"}, {"divide_gravitational_scale_by_hartmann_number", true}}, {});
    EXPECT_TRUE(contains(message, "physics.divide_gravitational_scale_by_hartmann_number is on, but physics.hartmann is 0 at one point of its range, so the scale would be divided by zero."))
        << message;
    EXPECT_NE(problemsWith({{"hartmann", "range(300, -100, -100)"}, {"divide_gravitational_scale_by_hartmann_number", true}}, {}), "") << "a range that counts down ends at 0";
    EXPECT_EQ(problemsWith({{"hartmann", "range(100, 400, 100)"}, {"divide_gravitational_scale_by_hartmann_number", true}}, {}), "");
    EXPECT_TRUE(contains(problemsWith({{"hartmann", 0}, {"divide_gravitational_scale_by_hartmann_number", true}}, {}), "physics.hartmann is 0, so the scale would be divided by zero."));
}

TEST(RangeSettingsTest, RangesThatMakeMoreRunsThanAWholeNumberCountsAreRefusedAndTheMessageSaysHowToFixThem) {
    const std::string message = problemsWith({{"grashof", "range(1, 70000, 1)"}, {"prandtl", "range(1, 70000, 1)"}}, {});
    EXPECT_TRUE(contains(message, "make more runs than the program can count")) << message;
    EXPECT_TRUE(contains(message, "at most 2147483647 runs can be made")) << message;
    EXPECT_TRUE(contains(message, "Give the ranges fewer values")) << message;
}

TEST(RangeSettingsTest, TheRunsAtEachPointCountTowardsTheMostThatCanBeMade) {
    const std::vector<std::string> sections = {sectionText("program", "{ \"what_to_do_with_this_file\": \"run(100000)\" }")};
    EXPECT_NE(problemsWith({{"grashof", "range(1, 30000, 1)"}}, sections), "") << "29999 points of 100000 runs are 2999900000 runs";
    EXPECT_EQ(problemsWith({{"grashof", "range(1, 20000, 1)"}}, sections), "") << "19999 points of 100000 runs are 1999900000 runs";
}

// ------------------------------------------------------------------------------------------------------------------
// What the documentation says
// ------------------------------------------------------------------------------------------------------------------

TEST(RangeSettingsTest, TheDocumentationExplainsTheNotationToAPersonWhoHasNeverMetIt) {
    const std::string text = physicsDescription();
    EXPECT_TRUE(contains(text, "A range is written \"range(start, stop, step)\", in quotes.")) << text;
    EXPECT_TRUE(contains(text, "It begins at the start, adds the step to get the next number")) << text;
    EXPECT_TRUE(contains(text, "the stop itself is never used")) << text;
    EXPECT_TRUE(contains(text, "\"range(1, 10, 2)\" is 1, 3, 5, 7 and 9 (the next, 11, is past 10)")) << text;
    EXPECT_TRUE(contains(text, "\"range(5, 0, -2)\" is 5, 3 and 1, because a negative step counts down")) << text;
    EXPECT_TRUE(contains(text, "All three numbers are needed, so write \"range(1, 10, 1)\" to count by one.")) << text;
}

TEST(RangeSettingsTest, TheDocumentationExplainsTheLoopsWithAWorkedExampleOfATripleLoop) {
    const std::string text = physicsDescription();
    EXPECT_TRUE(contains(text, "as nested loops")) << text;
    EXPECT_TRUE(contains(text, "With all three given as ranges it is a triple loop, and the number of points is the product of the three counts.")) << text;
    EXPECT_TRUE(contains(text, "make 5 x 3 x 3 = 45 points")) << text;
    EXPECT_TRUE(contains(text, "grashof, is the outermost loop and changes the slowest")) << text;
    EXPECT_TRUE(contains(text, "hartmann, is the innermost and changes at every point")) << text;
}

TEST(RangeSettingsTest, TheDocumentationSaysWhichSettingsTakeNoRangeAndWhatAnEmptyRangeIs) {
    const std::string text = physicsDescription();
    EXPECT_TRUE(contains(text, "aspect_ratio and width_ratio, is always one number")) << text;
    EXPECT_TRUE(contains(text, "\"range(5, 1, 2)\", is refused")) << text;
}

TEST(RangeSettingsTest, EachOfTheThreeConstantsGivesARangeAsAnExampleAndSaysWhichNumbersItCountsOut) {
    for (const char* name : {"grashof", "prandtl", "hartmann"}) {
        SCOPED_TRACE(name);
        const std::string details = flat(settingOf("physics", name).details);
        EXPECT_TRUE(contains(details, "This constant may be a range, written \"range(start, stop, step)\" in quotes, in place of a number")) << details;
        EXPECT_TRUE(contains(details, std::string("For example, \"") + name + "\": \"range(")) << details;
        EXPECT_TRUE(contains(details, "and not at the stop")) << details;
        EXPECT_TRUE(contains(settingOf("physics", name).summary, "range(start, stop, step)"));
    }
}

TEST(RangeSettingsTest, TheExampleRangeOfEachConstantLoadsAndIsTheRangeItsDocumentationNames) {
    for (const char* name : {"grashof", "prandtl", "hartmann"}) {
        SCOPED_TRACE(name);
        const std::string written = exampleRangeOf(name);
        EXPECT_EQ(problemsWith({{name, written}}, {}), "") << written;
        const SimulationConfig config = loadedWith({{name, written}});
        ASSERT_NE(config.sweep.find(std::string("physics.") + name), nullptr) << written;
        EXPECT_EQ(config.sweep.find(std::string("physics.") + name)->text(), written);
        EXPECT_TRUE(contains(flat(settingOf("physics", name).details), config.sweep.find(std::string("physics.") + name)->valuesText(8))) << "the example names the numbers it counts out";
    }
}
