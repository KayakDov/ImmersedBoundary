/**
 * @file RandomStartingValuesTest.cpp
 * @brief GoogleTest verification, without a GPU, of the starting values that a configuration draws at random: how the settings of the `initial` section read `uniform(low, high)`
 * and `gaussian(mean, standard_deviation)` and the seed, what a configuration that gets them wrong is told, which values a field gets, what Conv.out says of the start, and
 * that the example of the documentation is good.
 *
 * The grid of the tests is 2 x 3 x 4 intervals (StartingValueFiles.h). The parser of the text is tested in RandomStartTest.cpp, the drawing in RandomFieldTest.cpp, and the
 * files that a starting value may name in StartingFieldsTest.cpp.
 */
#include <gtest/gtest.h>

#include <optional>
#include <set>
#include <string>
#include <vector>

#include "StartingValueConfigs.h"
#include "StartingValueFiles.h"
#include "common/TemporaryFile.h"
#include "common/TextChecks.h"
#include "common/ThrownErrors.h"
#include "config/RandomStart.h"
#include "config/SimulationConfig.h"
#include "config/SimulationConfigSchema.h"
#include "setup/RandomField.h"
#include "setup/StartingFields.h"

namespace {

using initial_fields_file::Field;
using nlohmann::json;
using starting_fields::settingOf;
using starting_fields::valueOf;
using starting_value_configs::configWithInitial;
using starting_value_configs::loadedWithInitial;
using starting_value_configs::problemsWithInitial;
using starting_value_configs::problemsWithInitialAndRestart;
using starting_value_configs::problemsWithInitialInPrecision;
using starting_value_configs::schemaSettingOf;
using starting_value_configs::sectionNaming;
using starting_value_files::smallGrid;
using test_errors::invalidArgumentOf;
using test_errors::runtimeErrorOf;
using test_files::TemporaryFile;
using test_text::contains;

const std::vector<Field> kEveryField = starting_value_files::everyField();

/// @return The text of an initial section that gives `field` the random start written `start`, and the seed `seed`.
std::string sectionDrawing(Field field, const std::string& start, int seed) {
    json section = json::parse(sectionNaming(field, start));
    section["random_seed"] = seed;
    return section.dump();
}

/// @return The configuration that gives `field` the random start written `start`, with the seed `seed`.
SimulationConfig drawing(Field field, const std::string& start, int seed) { return loadedWithInitial(sectionDrawing(field, start, seed)); }

/// @return A configuration, which no file would load, that gives every field in `fields` the random start written `start` and gives no seed.
SimulationConfig drawingWithoutASeed(const std::vector<Field>& fields, const std::string& start) {
    SimulationConfig config;
    for (const Field field : fields) schemaSettingOf(field)->assign(config, json(start));
    return config;
}

}  // namespace

// ------------------------------------------------------------------------------------------------------------------
// What the settings read
// ------------------------------------------------------------------------------------------------------------------

TEST(RandomStartingValuesTest, EachFieldCanBeStartedAtRandomAndNoOtherFieldIsAffected) {
    for (const Field field : kEveryField) {
        SCOPED_TRACE(settingOf(field));
        const SimulationConfig config = drawing(field, "uniform(-1e-06, 1e-06)", 7);
        for (const Field other : kEveryField) {
            EXPECT_EQ(valueOf(config, other).isRandom(), other == field) << settingOf(other);
            EXPECT_EQ(valueOf(config, other).isNumber(), other != field) << settingOf(other);
        }
        EXPECT_EQ(valueOf(config, field).randomStart(), RandomStart::uniform(-1e-6, 1e-6));
        EXPECT_EQ(config.initialRandomSeed, std::optional<int>(7));
    }
}

TEST(RandomStartingValuesTest, ABellCurveAndARangeCanBeGivenToDifferentFieldsAtOnce) {
    const SimulationConfig config = loadedWithInitial(R"json({ "temperature_deviation": "gaussian(0, 1e-5)", "pressure": "Uniform(-1, 1)",
                                                           "velocity": { "x": 3.5, "y": "gaussian(1, 0.5)" }, "random_seed": 12345 })json");
    EXPECT_EQ(valueOf(config, Field::TemperatureDeviation).randomStart(), RandomStart::gaussian(0.0, 1e-5));
    EXPECT_EQ(valueOf(config, Field::Pressure).randomStart(), RandomStart::uniform(-1.0, 1.0));
    EXPECT_EQ(valueOf(config, Field::VelocityX).number(), 3.5);
    EXPECT_EQ(valueOf(config, Field::VelocityY).randomStart(), RandomStart::gaussian(1.0, 0.5));
    EXPECT_EQ(valueOf(config, Field::VelocityZ).number(), 1e-6);
    EXPECT_EQ(config.initialRandomSeed, std::optional<int>(12345));
}

TEST(RandomStartingValuesTest, AStartingValueReadsBackAsTheTextOfItsRandomStart) {
    const config_schema::LoadedConfig loadedConfig = config_schema::loadConfig(configWithInitial(sectionDrawing(Field::Pressure, "UNIFORM( -1.0D-6 , 1e-6)", 4), "", "double"), "the test");
    const config_schema::Setting* setting = config_schema::findSetting("initial", "pressure");
    ASSERT_NE(setting, nullptr);
    EXPECT_EQ(setting->valueOf(loadedConfig.config), json("uniform(-1e-06, 1e-06)"));
    EXPECT_TRUE(contains(config_schema::renderResolvedSettings(loadedConfig), "  pressure = \"uniform(-1e-06, 1e-06)\"\n"));
    EXPECT_TRUE(contains(config_schema::renderResolvedSettings(loadedConfig), "  random_seed = 4\n"));
}

TEST(RandomStartingValuesTest, ARandomStartAssignedAfterAReadBackIsTheSameStart) {
    for (const Field field : kEveryField) {
        SCOPED_TRACE(settingOf(field));
        const SimulationConfig config = drawingWithoutASeed({field}, "gaussian(0.25, 1e-05)");
        SimulationConfig other;
        schemaSettingOf(field)->assign(other, schemaSettingOf(field)->valueOf(config));
        EXPECT_EQ(valueOf(other, field), valueOf(config, field));
    }
}

// ------------------------------------------------------------------------------------------------------------------
// The seed
// ------------------------------------------------------------------------------------------------------------------

TEST(RandomStartingValuesTest, TheSeedHasNoDefaultAndIsNotRequiredUntilAStartIsRandom) {
    const config_schema::Setting* setting = config_schema::findSetting("initial", "random_seed");
    ASSERT_NE(setting, nullptr);
    EXPECT_EQ(setting->kind, config_schema::ValueKind::WholeNumber);
    EXPECT_TRUE(setting->mayBeNull);
    EXPECT_FALSE(setting->isRequired);
    EXPECT_TRUE(setting->valueOf(SimulationConfig{}).is_null());
    EXPECT_FALSE(SimulationConfig{}.initialRandomSeed.has_value());
}

TEST(RandomStartingValuesTest, ARandomStartWithoutASeedIsRefusedAndSaysWhatToDo) {
    const std::string message = problemsWithInitial(R"json({ "pressure": "uniform(0, 1)" })json");
    EXPECT_TRUE(contains(message, "has 1 problem")) << message;
    EXPECT_TRUE(contains(message, "initial.random_seed is null, but initial.pressure starts from random values, which are drawn from the seed.")) << message;
    EXPECT_TRUE(contains(message, "Give it a whole number of at least 0: the same number gives the same start every time, and another number gives another start.")) << message;
    EXPECT_NE(problemsWithInitial(R"json({ "pressure": "uniform(0, 1)", "random_seed": null })json"), "") << "a null seed is no seed";
}

TEST(RandomStartingValuesTest, EveryFieldThatStartsAtRandomIsNamedWhenTheSeedIsMissing) {
    const std::string message = problemsWithInitial(R"json({ "pressure": "uniform(0, 1)", "velocity": { "x": "gaussian(0, 1)" } })json");
    EXPECT_TRUE(contains(message, "has 1 problem")) << message;
    EXPECT_TRUE(contains(message, "but initial.velocity.x, initial.pressure start from random values")) << message;
}

TEST(RandomStartingValuesTest, ASeedThatNothingNeedsIsAllowedAndIgnored) {
    EXPECT_EQ(problemsWithInitial(R"json({ "pressure": 0.5, "random_seed": 9 })json"), "");
    EXPECT_EQ(problemsWithInitial(R"json({ "random_seed": 9 })json"), "");
    EXPECT_EQ(problemsWithInitial(R"json({ "random_seed": null })json"), "");
}

TEST(RandomStartingValuesTest, ASeedMustBeAWholeNumberThatIsNotNegativeAndFitsTheSetting) {
    EXPECT_TRUE(contains(problemsWithInitial(R"json({ "random_seed": -1 })json"), "initial.random_seed must be at least 0, but the file gives -1."));
    EXPECT_TRUE(contains(problemsWithInitial(R"json({ "random_seed": 1.5 })json"), "initial.random_seed must be a whole number, but the file gives 1.5"));
    EXPECT_TRUE(contains(problemsWithInitial(R"json({ "random_seed": "12" })json"), "initial.random_seed must be a whole number"));
    EXPECT_TRUE(contains(problemsWithInitial(R"json({ "random_seed": 99999999999 })json"), "initial.random_seed is too large to be a whole-number setting"));
    EXPECT_EQ(problemsWithInitial(R"json({ "random_seed": 0 })json"), "");
    EXPECT_EQ(problemsWithInitial(R"json({ "random_seed": 2147483647 })json"), "");
}

// ------------------------------------------------------------------------------------------------------------------
// What is wrong with the text
// ------------------------------------------------------------------------------------------------------------------

TEST(RandomStartingValuesTest, ARandomStartThatIsWrongIsReportedWithTheSettingAndTheReason) {
    const std::string message = problemsWithInitial(R"json({ "pressure": "uniform(1)", "random_seed": 1 })json");
    EXPECT_TRUE(contains(message, "has 1 problem")) << message;
    EXPECT_TRUE(contains(message, "initial.pressure: uniform(low, high) takes two numbers, but \"uniform(1)\" gives 1.")) << message;
}

TEST(RandomStartingValuesTest, EveryRandomStartThatIsWrongIsReported) {
    const std::string message = problemsWithInitial(R"json({ "pressure": "uniform(2, 1)", "velocity": { "z": "gaussian(0, -1)", "y": "gaussian(0, 1" }, "random_seed": 1 })json");
    EXPECT_TRUE(contains(message, "has 3 problems")) << message;
    EXPECT_TRUE(contains(message, "initial.pressure: uniform(2, 1): low must not be above high.")) << message;
    EXPECT_TRUE(contains(message, "initial.velocity.z: gaussian(0, -1): standard_deviation must not be negative.")) << message;
    EXPECT_TRUE(contains(message, "initial.velocity.y: \"gaussian(0, 1\" has no closing bracket; write it as gaussian(mean, standard_deviation).")) << message;
}

TEST(RandomStartingValuesTest, AValueThatIsNeitherANumberNorTextSaysWhatIsAccepted) {
    const std::string message = problemsWithInitial(R"json({ "pressure": true })json");
    EXPECT_TRUE(contains(message, "initial.pressure must be a number, the name of a text file in quotes, or uniform(low, high) or gaussian(mean, standard_deviation) in quotes, but the file gives true")) << message;
}

TEST(RandomStartingValuesTest, ANameThatIsSpeltWrongAndHasABracketIsReportedAsAFileThatTheReaderCannotOpenWithAHint) {
    const std::string message = problemsWithInitial(R"json({ "pressure": "unifrom(0, 1)" })json");
    EXPECT_TRUE(contains(message, "initial.pressure: cannot open the initial fields file unifrom(0, 1)")) << message;
    EXPECT_TRUE(contains(message, "If unifrom(0, 1) was meant as a random start, write it as uniform(low, high) or gaussian(mean, standard_deviation).")) << message;
    EXPECT_FALSE(contains(problemsWithInitial(R"json({ "pressure": "missing_file.txt" })json"), "was meant as a random start"));
}

// ------------------------------------------------------------------------------------------------------------------
// Beside a restart file, and in the precision of the run
// ------------------------------------------------------------------------------------------------------------------

TEST(RandomStartingValuesTest, ARandomStartCannotBeCombinedWithARestartFile) {
    const std::string restart = R"json({ "resume_from_this_restart_file": "checkpoint.cfdc" })json";
    const std::string message = problemsWithInitialAndRestart(sectionDrawing(Field::Pressure, "uniform(0, 1)", 1), restart);
    EXPECT_TRUE(contains(message, "has 1 problem")) << message;
    EXPECT_TRUE(contains(message, "initial.pressure draws random values, and restart.resume_from_this_restart_file is set, but a run that resumes takes every field from its restart file")) << message;
    EXPECT_EQ(problemsWithInitialAndRestart(R"json({ "random_seed": 1 })json", restart), "") << "the seed alone is ignored, as the numbers are";
}

TEST(RandomStartingValuesTest, AFileAndARandomStartBesideARestartFileAreBothReported) {
    const TemporaryFile file("cfd_random_starting_values_restart.txt", starting_value_files::valuesAloneFor(Field::Pressure));
    json section = json::parse(sectionNaming(Field::Pressure, file.path()));
    section["velocity"] = json::object({{"x", "gaussian(0, 1)"}});
    section["random_seed"] = 2;
    const std::string message = problemsWithInitialAndRestart(section.dump(), R"json({ "resume_from_this_restart_file": "checkpoint.cfdc" })json");
    EXPECT_TRUE(contains(message, "has 2 problems")) << message;
    EXPECT_TRUE(contains(message, "initial.velocity.x draws random values, and restart.resume_from_this_restart_file is set")) << message;
    EXPECT_TRUE(contains(message, "initial.pressure names a file, and restart.resume_from_this_restart_file is set")) << message;
}

TEST(RandomStartingValuesTest, AStartThatCanGiveValuesTooLargeForSinglePrecisionIsRefusedOnlyInSinglePrecision) {
    const std::string section = sectionDrawing(Field::Pressure, "gaussian(0, 1e38)", 1);
    EXPECT_EQ(problemsWithInitialInPrecision(section, "double"), "");
    const std::string message = problemsWithInitialInPrecision(section, "single");
    EXPECT_TRUE(contains(message, "initial.pressure: gaussian(0, 1e+38) can give values as large as 9e+38, which is too large for single precision (numerics.floating_point_precision).")) << message;
    EXPECT_EQ(problemsWithInitialInPrecision(sectionDrawing(Field::Pressure, "uniform(-3e38, 3e38)", 1), "single"), "") << "3e38 fits in 32 bits";
    EXPECT_NE(problemsWithInitialInPrecision(sectionDrawing(Field::Pressure, "uniform(0, 4e38)", 1), "single"), "");
}

TEST(RandomStartingValuesTest, AStartThatCanGiveValuesTooLargeForDoublePrecisionIsRefused) {
    const std::string message = problemsWithInitialInPrecision(sectionDrawing(Field::VelocityZ, "gaussian(1e308, 1e307)", 1), "double");
    EXPECT_TRUE(contains(message, "initial.velocity.z: gaussian(1e+308, 1e+307) can give values as large as")) << message;
    EXPECT_TRUE(contains(message, "which is too large for double precision")) << message;
}

// ------------------------------------------------------------------------------------------------------------------
// The values of a field
// ------------------------------------------------------------------------------------------------------------------

TEST(RandomStartingValuesTest, ARandomFieldHasOneValueForEachCellAndTakesThemFromTheStreamOfItsOwnNumber) {
    const StaggeredGrid grid = smallGrid();
    for (const Field field : kEveryField) {
        SCOPED_TRACE(settingOf(field));
        const SimulationConfig config = drawing(field, "gaussian(2, 0.5)", 77);
        const HostField<double> values = starting_fields::cellValuesOf<double>(config, field, grid);
        const XYZ<int> extents = initial_fields_file::extentsOf(field, grid);
        EXPECT_EQ(values.extents.x, extents.x);
        EXPECT_EQ(values.extents.y, extents.y);
        EXPECT_EQ(values.extents.z, extents.z);
        EXPECT_EQ(values.cells, random_field::draw<double>(RandomStart::gaussian(2.0, 0.5), 77, (int)field, starting_value_files::countOf(field)));
    }
}

TEST(RandomStartingValuesTest, FieldsThatAreGivenTheSameStartAndTheSeedGetValuesThatDoNotFollowOneAnother) {
    SimulationConfig config = drawingWithoutASeed(kEveryField, "uniform(0, 1)");
    config.initialRandomSeed = 5;
    std::set<double> firsts;
    for (const Field field : kEveryField) firsts.insert(starting_fields::cellValuesOf<double>(config, field, smallGrid()).cells.front());
    EXPECT_EQ(firsts.size(), kEveryField.size());
}

TEST(RandomStartingValuesTest, TheValuesOfAFieldDoNotDependOnWhatTheOtherFieldsStartFrom) {
    const SimulationConfig alone = drawing(Field::VelocityY, "uniform(0, 1)", 5);
    SimulationConfig crowded = drawingWithoutASeed(kEveryField, "gaussian(0, 3)");
    crowded.initialRandomSeed = 5;
    schemaSettingOf(Field::VelocityY)->assign(crowded, json("uniform(0, 1)"));
    EXPECT_EQ(starting_fields::cellValuesOf<double>(alone, Field::VelocityY, smallGrid()).cells, starting_fields::cellValuesOf<double>(crowded, Field::VelocityY, smallGrid()).cells);
}

TEST(RandomStartingValuesTest, AnotherSeedGivesAnotherStart) {
    const HostField<double> first = starting_fields::cellValuesOf<double>(drawing(Field::Pressure, "uniform(0, 1)", 1), Field::Pressure, smallGrid());
    const HostField<double> second = starting_fields::cellValuesOf<double>(drawing(Field::Pressure, "uniform(0, 1)", 2), Field::Pressure, smallGrid());
    EXPECT_NE(first.cells, second.cells);
}

TEST(RandomStartingValuesTest, ASinglePrecisionRunGetsTheDoublePrecisionValuesRounded) {
    const SimulationConfig config = drawing(Field::TemperatureDeviation, "gaussian(0, 1e-05)", 3);
    const HostField<double> wide = starting_fields::cellValuesOf<double>(config, Field::TemperatureDeviation, smallGrid());
    const HostField<float> narrow = starting_fields::cellValuesOf<float>(config, Field::TemperatureDeviation, smallGrid());
    ASSERT_EQ(narrow.cells.size(), wide.cells.size());
    for (size_t i = 0; i < wide.cells.size(); ++i) EXPECT_EQ(narrow.cells[i], (float)wide.cells[i]) << i;
}

TEST(RandomStartingValuesTest, AFieldThatIsReadFromAFileGetsTheValuesOfTheFileAndNeedsNoSeed) {
    const TemporaryFile file("cfd_random_starting_values_file.txt", starting_value_files::valuesAloneFor(Field::Pressure));
    const SimulationConfig config = loadedWithInitial(sectionNaming(Field::Pressure, file.path()));
    const HostField<double> values = starting_fields::cellValuesOf<double>(config, Field::Pressure, smallGrid());
    EXPECT_EQ(values.cells, initial_fields_file::readField<double>(file.path(), Field::Pressure, smallGrid()).cells);
}

TEST(RandomStartingValuesTest, ARandomFieldWithoutASeedIsRefusedWhereItIsDrawnToo) {
    const SimulationConfig config = drawingWithoutASeed({Field::Pressure}, "uniform(0, 1)");
    const std::string message = invalidArgumentOf([&] { starting_fields::cellValuesOf<double>(config, Field::Pressure, smallGrid()); });
    EXPECT_TRUE(contains(message, "initial.random_seed is null, but initial.pressure starts from random values")) << message;
}

// ------------------------------------------------------------------------------------------------------------------
// What Conv.out says
// ------------------------------------------------------------------------------------------------------------------

TEST(RandomStartingValuesTest, ARunSaysWhichFieldsAreDrawnAtRandomWithWhichSeedAndWhichStartFromNumbers) {
    SimulationConfig config = drawingWithoutASeed({Field::Pressure}, "uniform(0, 1)");
    config.initialRandomSeed = 3;
    const std::vector<std::string> notes = starting_fields::notesOnTheStart(config);
    ASSERT_EQ(notes.size(), 2u);
    EXPECT_EQ(notes[0], " Starting values are drawn at random, with initial.random_seed = 3: pressure from uniform(0, 1).");
    EXPECT_EQ(notes[1], " The other fields start from the numbers of the initial section: temperature_deviation = 1e-06, x_velocity = 1e-05, y_velocity = 1e-06, z_velocity = 1e-06.");
}

TEST(RandomStartingValuesTest, ARunThatReadsFilesDrawsAtRandomAndUsesNumbersHasALineForEach) {
    SimulationConfig config;
    schemaSettingOf(Field::TemperatureDeviation)->assign(config, json("T.txt"));
    schemaSettingOf(Field::VelocityX)->assign(config, json("gaussian(0, 1e-05)"));
    schemaSettingOf(Field::Pressure)->assign(config, json("uniform(-1, 1)"));
    config.initialRandomSeed = 11;
    const std::vector<std::string> notes = starting_fields::notesOnTheStart(config);
    ASSERT_EQ(notes.size(), 3u);
    EXPECT_EQ(notes[0], " Starting values are read from files: temperature_deviation from T.txt.");
    EXPECT_EQ(notes[1], " Starting values are drawn at random, with initial.random_seed = 11: x_velocity from gaussian(0, 1e-05), pressure from uniform(-1, 1).");
    EXPECT_EQ(notes[2], " The other fields start from the numbers of the initial section: y_velocity = 1e-06, z_velocity = 1e-06.");
}

TEST(RandomStartingValuesTest, ARunWhoseEveryFieldIsDrawnAtRandomHasNoLineForNumbers) {
    SimulationConfig config = drawingWithoutASeed(kEveryField, "uniform(0, 1)");
    config.initialRandomSeed = 1;
    EXPECT_EQ(starting_fields::notesOnTheStart(config).size(), 1u);
}

// ------------------------------------------------------------------------------------------------------------------
// The documentation
// ------------------------------------------------------------------------------------------------------------------

/// The example of the documentation loads, and gives the fields the starts that the text around it says.
TEST(RandomStartingValuesTest, TheConfigurationInTheDocumentationIsGoodAndGivesTheStartsThatItSays) {
    const config_schema::Setting* setting = config_schema::findSetting("initial", "random_seed");
    ASSERT_NE(setting, nullptr);
    const size_t begin = setting->details.find("    \"initial\": {");
    ASSERT_NE(begin, std::string::npos) << "the example is missing from the documentation";
    const json example = json::parse("{" + setting->details.substr(begin, setting->details.find("\n\n", begin) - begin) + "}");
    json document = json::parse(configWithInitial("", "", "double"));
    document["initial"] = example["initial"];
    const config_schema::LoadedConfig loadedConfig = config_schema::loadConfig(document.dump(), "the test");
    EXPECT_EQ(valueOf(loadedConfig.config, Field::TemperatureDeviation).randomStart(), RandomStart::gaussian(0.0, 1e-5));
    EXPECT_EQ(valueOf(loadedConfig.config, Field::Pressure).randomStart(), RandomStart::uniform(-1e-6, 1e-6));
    EXPECT_EQ(valueOf(loadedConfig.config, Field::VelocityX).number(), 1e-5);
    EXPECT_EQ(loadedConfig.config.initialRandomSeed, std::optional<int>(12345));
}

TEST(RandomStartingValuesTest, EverySettingOfAFieldSaysThatItMayBeDrawnAtRandomAndNamesTheSeed) {
    for (const Field field : kEveryField) {
        SCOPED_TRACE(settingOf(field));
        const std::string& summary = schemaSettingOf(field)->summary;
        EXPECT_TRUE(contains(summary, "\"uniform(low, high)\"")) << summary;
        EXPECT_TRUE(contains(summary, "\"gaussian(mean, standard_deviation)\"")) << summary;
        EXPECT_TRUE(contains(summary, "initial.random_seed")) << summary;
    }
}
