/**
 * @file StartingFieldsTest.cpp
 * @brief GoogleTest verification, without a GPU, of the settings of the `initial` section: that each of the five fields has its own setting, which is a number or the
 * name of a file; that a file is checked when the configuration is loaded, against the grid and the precision of the run, and refused beside a restart file; what Conv.out
 * says of where a start comes from; and that the example files and the example of the documentation are good.
 *
 * The grid of the tests is 2 x 3 x 4 intervals (StartingValueFiles.h). The reader of the files is tested in InitialFieldsFileTest.cpp, the settings of earlier versions in
 * OldInitialSettingsTest.cpp, and the runs that start from such files in CfdSimulationInitialFieldsTest.cu.
 */
#include <gtest/gtest.h>

#include <set>
#include <string>

#include "StartingValueConfigs.h"
#include "StartingValueFiles.h"
#include "common/TemporaryFile.h"
#include "common/TextChecks.h"
#include "common/ThrownErrors.h"
#include "config/ShippedDocuments.h"
#include "config/SimulationConfig.h"
#include "config/SimulationConfigSchema.h"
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
using starting_value_configs::sectionText;
using starting_value_files::valuesAloneFor;
using test_errors::runtimeErrorOf;
using test_files::TemporaryFile;
using test_text::contains;

const std::vector<Field> kEveryField = starting_value_files::everyField();

/// @return The text of an initial section that gives the pressure the name of `path`.
std::string pressureFrom(const std::string& path) { return "{ \"pressure\": \"" + path + "\" }"; }

/// @return A file with a section for each field, each holding the values 0, 1, 2 and so on, as many as the field has on the small grid.
std::string everyFieldInSections() {
    std::string text;
    for (const initial_fields_file::FieldName& known : initial_fields_file::fieldNames())
        text += starting_value_files::section(known.name, starting_value_files::countOf(known.field), 0);
    return text;
}

}  // namespace

// ------------------------------------------------------------------------------------------------------------------
// Which setting starts which field
// ------------------------------------------------------------------------------------------------------------------

/// The settings of the five fields are all the settings that hold a number or a file name, and each is found where the table puts it.
TEST(StartingFieldsTest, EachFieldHasOneSettingThatTheSchemaKnowsAndNoOtherSettingStartsAField) {
    std::set<std::string> ofTheFields;
    for (const Field field : kEveryField) {
        const std::string path = settingOf(field);
        const config_schema::Setting* setting = schemaSettingOf(field);
        ASSERT_NE(setting, nullptr) << path;
        EXPECT_EQ(setting->kind, config_schema::ValueKind::StartingValue) << path;
        EXPECT_TRUE(ofTheFields.insert(path).second) << path << " starts two fields";
    }
    std::set<std::string> ofTheSchema;
    for (const config_schema::Setting& setting : config_schema::allSettings())
        if (setting.kind == config_schema::ValueKind::StartingValue) ofTheSchema.insert(setting.path());
    EXPECT_EQ(ofTheFields, ofTheSchema);
}

/// Setting a field's setting changes that field's starting value and no other.
TEST(StartingFieldsTest, TheSettingOfAFieldGivesThatFieldItsStartingValueAndNoOtherField) {
    const SimulationConfig defaults;
    for (const Field field : kEveryField) {
        SCOPED_TRACE(settingOf(field));
        SimulationConfig config;
        schemaSettingOf(field)->assign(config, json(0.5));
        for (const Field other : kEveryField) {
            EXPECT_FALSE(valueOf(config, other).isFile());
            const double expected = other == field ? 0.5 : valueOf(defaults, other).number();
            EXPECT_EQ(valueOf(config, other).number(), expected) << settingOf(other);
        }
    }
}

TEST(StartingFieldsTest, WithoutTheSettingsEveryFieldStartsFromTheConstantOfTheOriginal) {
    const SimulationConfig config = loadedWithInitial("");
    EXPECT_EQ(valueOf(config, Field::TemperatureDeviation).number(), 1e-6);
    EXPECT_EQ(valueOf(config, Field::VelocityX).number(), 10e-6);
    EXPECT_EQ(valueOf(config, Field::VelocityY).number(), 1e-6);
    EXPECT_EQ(valueOf(config, Field::VelocityZ).number(), 1e-6);
    EXPECT_EQ(valueOf(config, Field::Pressure).number(), 1e-6);
    for (const Field field : kEveryField) EXPECT_FALSE(valueOf(config, field).isFile());
}

TEST(StartingFieldsTest, ANumberGivenInTheFileIsKeptWhateverItsSignAndSize) {
    const SimulationConfig config = loadedWithInitial(R"({ "temperature_deviation": -0.25, "pressure": 3, "velocity": { "x": 1e-9, "z": 12345.5 } })");
    EXPECT_EQ(valueOf(config, Field::TemperatureDeviation).number(), -0.25);
    EXPECT_EQ(valueOf(config, Field::Pressure).number(), 3.0);
    EXPECT_EQ(valueOf(config, Field::VelocityX).number(), 1e-9);
    EXPECT_EQ(valueOf(config, Field::VelocityY).number(), 1e-6) << "the one that the file leaves out keeps the constant";
    EXPECT_EQ(valueOf(config, Field::VelocityZ).number(), 12345.5);
}

// ------------------------------------------------------------------------------------------------------------------
// The files
// ------------------------------------------------------------------------------------------------------------------

TEST(StartingFieldsTest, AGoodFileNamedByAnyFieldLoadsAndItsNameIsKeptForThatFieldAlone) {
    for (const Field field : kEveryField) {
        SCOPED_TRACE(settingOf(field));
        const TemporaryFile file("cfd_starting_fields_good.txt", valuesAloneFor(field));
        const SimulationConfig config = loadedWithInitial(sectionNaming(field, file.path()));
        for (const Field other : kEveryField) {
            EXPECT_EQ(valueOf(config, other).isFile(), other == field) << settingOf(other);
            if (other == field) {
                EXPECT_EQ(valueOf(config, other).fileName(), file.path());
            }
        }
    }
}

/// One file with a section for each field is named by all five settings, and each takes its own section.
TEST(StartingFieldsTest, OneFileWithASectionForEachFieldCanBeNamedByEverySetting) {
    const TemporaryFile file("cfd_starting_fields_sections.txt", everyFieldInSections());
    const std::string section = "{ \"temperature_deviation\": \"" + file.path() + "\", \"pressure\": \"" + file.path() + "\", \"velocity\": { \"x\": \"" + file.path() +
                                "\", \"y\": \"" + file.path() + "\", \"z\": \"" + file.path() + "\" } }";
    const SimulationConfig config = loadedWithInitial(section);
    for (const Field field : kEveryField) EXPECT_EQ(valueOf(config, field).fileName(), file.path()) << settingOf(field);
}

/// The file is read when the configuration is loaded, so a wrong file stops the run before a GPU is touched, and checking the file says so.
TEST(StartingFieldsTest, AFileThatIsWrongIsReportedAtLoadingWithTheSettingTheFileAndTheLine) {
    const TemporaryFile tooShort("cfd_starting_fields_short.txt", starting_value_files::bareValues(starting_value_files::countOf(Field::VelocityX) - 1, 0));
    const std::string message = problemsWithInitial(sectionNaming(Field::VelocityX, tooShort.path()));
    EXPECT_TRUE(contains(message, "initial.velocity.x: " + tooShort.path() + ", line 1: the values of x_velocity, which begin here, number 39")) << message;
    EXPECT_TRUE(contains(message, "2 x 4 x 5 = 40 values on a grid of 2 x 3 x 4 intervals")) << "the grid of the configuration, not another: " << message;

    const std::string missing = problemsWithInitial(pressureFrom(testing::TempDir() + "cfd_starting_fields_missing.txt"));
    EXPECT_TRUE(contains(missing, "initial.pressure: cannot open the initial fields file")) << missing;
}

TEST(StartingFieldsTest, EveryFileThatIsWrongIsReportedAndAFileThatIsGoodAlongsideItIsNot) {
    const TemporaryFile wrongPressure("cfd_starting_fields_wrong_pressure.txt", "1 2 3\n");
    const TemporaryFile goodTemperature("cfd_starting_fields_good_temperature.txt", valuesAloneFor(Field::TemperatureDeviation));
    const TemporaryFile wrongVelocity("cfd_starting_fields_wrong_velocity.txt", "pressure\n1\n");
    const std::string message = problemsWithInitial("{ \"temperature_deviation\": \"" + goodTemperature.path() + "\", \"pressure\": \"" + wrongPressure.path() +
                                           "\", \"velocity\": { \"z\": \"" + wrongVelocity.path() + "\" } }");
    EXPECT_TRUE(contains(message, "has 2 problems")) << message;
    EXPECT_TRUE(contains(message, "initial.pressure: ")) << message;
    EXPECT_TRUE(contains(message, "initial.velocity.z: ")) << message;
    EXPECT_FALSE(contains(message, "initial.temperature_deviation")) << message;
}

/// A file written for another grid has other counts, and is refused by them.
TEST(StartingFieldsTest, AFileWrittenForAnotherGridIsRefused) {
    const initial_fields_file::Field field = Field::VelocityY;
    const StaggeredGrid other(XYZ<int>(2, 2, 2));
    const TemporaryFile file("cfd_starting_fields_other_grid.txt", starting_value_files::bareValues(cellCount(initial_fields_file::extentsOf(field, other)), 0));
    EXPECT_NE(problemsWithInitial(sectionNaming(field, file.path())), "");
}

TEST(StartingFieldsTest, AFileCannotBeCombinedWithARestartFile) {
    const TemporaryFile file("cfd_starting_fields_restart.txt", valuesAloneFor(Field::Pressure));
    const std::string message = problemsWithInitialAndRestart(pressureFrom(file.path()), R"({ "resume_from_this_restart_file": "checkpoint.cfdc" })");
    EXPECT_TRUE(contains(message, "initial.pressure names a file, and restart.resume_from_this_restart_file is set, but a run that resumes takes every field from its restart file")) << message;
    EXPECT_EQ(problemsWithInitialAndRestart("", R"({ "resume_from_this_restart_file": "checkpoint.cfdc" })"), "") << "the restart file alone is fine";
    EXPECT_EQ(problemsWithInitialAndRestart("{ \"pressure\": 0.5 }", R"({ "resume_from_this_restart_file": "checkpoint.cfdc" })"), "") << "and so are numbers beside it, which it ignores";
    EXPECT_EQ(problemsWithInitial(pressureFrom(file.path())), "") << "and so is the file alone";
}

/// The range of a number is the run's: 1e39 is a pressure in double precision and not in single.
TEST(StartingFieldsTest, TheFileIsCheckedAgainstThePrecisionOfTheRun) {
    std::string text = "1e39 ";
    for (size_t i = 1; i < starting_value_files::countOf(Field::Pressure); ++i) text += "0 ";
    const TemporaryFile file("cfd_starting_fields_large.txt", text);
    EXPECT_EQ(problemsWithInitialInPrecision(pressureFrom(file.path()), "double"), "");
    const std::string message = problemsWithInitialInPrecision(pressureFrom(file.path()), "single");
    EXPECT_TRUE(contains(message, "\"1e39\" is too large for single precision")) << message;
}

/// Reading the settings back is how checking a file shows them, so the name has to come back as it went in.
TEST(StartingFieldsTest, TheNameOfAFileReadsBackAsItWasGiven) {
    const TemporaryFile file("cfd_starting_fields_readback.txt", valuesAloneFor(Field::Pressure));
    const config_schema::LoadedConfig config = config_schema::loadConfig(configWithInitial(pressureFrom(file.path()), "", "double"), "the test");
    const config_schema::Setting* setting = config_schema::findSetting("initial", "pressure");
    ASSERT_NE(setting, nullptr);
    EXPECT_EQ(setting->valueOf(config.config), json(file.path()));
    EXPECT_TRUE(config.settingsGivenByFile.count("initial.pressure"));
    EXPECT_TRUE(contains(config_schema::renderResolvedSettings(config), "  pressure = \"" + file.path() + "\"\n"));
}

// ------------------------------------------------------------------------------------------------------------------
// What Conv.out says
// ------------------------------------------------------------------------------------------------------------------

TEST(StartingFieldsTest, ARunThatStartsFromNumbersAloneSaysNothingOfItsStart) {
    EXPECT_TRUE(starting_fields::notesOnTheStart(SimulationConfig()).empty());
}

TEST(StartingFieldsTest, ARunSaysWhichFieldsAreReadFromFilesAndWhichStartFromNumbers) {
    SimulationConfig config;
    config_schema::findSetting("initial", "temperature_deviation")->assign(config, json("T.txt"));
    config_schema::findSetting("initial.velocity", "x")->assign(config, json("X.txt"));
    config_schema::findSetting("initial.velocity", "z")->assign(config, json(4e-5));
    const std::vector<std::string> notes = starting_fields::notesOnTheStart(config);
    ASSERT_EQ(notes.size(), 2u);
    EXPECT_EQ(notes[0], " Starting values are read from files: temperature_deviation from T.txt, x_velocity from X.txt.");
    EXPECT_EQ(notes[1], " The other fields start from the numbers of the initial section: y_velocity = 1e-06, z_velocity = 4e-05, pressure = 1e-06.");
}

TEST(StartingFieldsTest, ARunWhoseEveryFieldIsReadFromAFileHasNoLineForNumbers) {
    SimulationConfig config;
    for (const Field field : kEveryField) schemaSettingOf(field)->assign(config, json("F.txt"));
    EXPECT_EQ(starting_fields::notesOnTheStart(config).size(), 1u);
}

// ------------------------------------------------------------------------------------------------------------------
// The documentation
// ------------------------------------------------------------------------------------------------------------------

/// The configuration that the documentation shows names real settings and nothing else: the only thing wrong with it is the file that it names, which the reader is not given.
TEST(StartingFieldsTest, TheConfigurationInTheDocumentationNamesRealSettings) {
    const config_schema::Setting* setting = config_schema::findSetting("initial", "temperature_deviation");
    ASSERT_NE(setting, nullptr);
    const size_t begin = setting->details.find("    \"initial\": {");
    ASSERT_NE(begin, std::string::npos) << "the example is missing from the documentation";
    const json example = json::parse("{" + setting->details.substr(begin, setting->details.find("\n\n", begin) - begin) + "}");
    json document = json::parse(configWithInitial("", "", "double"));
    document["initial"] = example["initial"];
    const std::string message = runtimeErrorOf([&] { config_schema::loadConfig(document.dump(), "the test"); });
    EXPECT_TRUE(contains(message, "has 1 problem")) << message;
    EXPECT_TRUE(contains(message, "initial.temperature_deviation: cannot open the initial fields file start_temperature.txt")) << message;
}

// ------------------------------------------------------------------------------------------------------------------
// The example files that ship
// ------------------------------------------------------------------------------------------------------------------

namespace {

const StaggeredGrid kExampleGrid(XYZ<int>(2, 1, 1));

/// @return The path of a file of the folder exampleStartingValues, which ships in docs/cfdSolver.
std::string examplePath(const std::string& name) { return shipped_documents::solverDocumentPath("exampleStartingValues/" + name); }

}  // namespace

TEST(StartingValueExamplesTest, TheTemperatureFileIsAGoodFileOfTheTemperatureDeviationForTheGridItNames) {
    const HostField<double> values = initial_fields_file::readField<double>(examplePath("temperature_deviation_for_2x1x1.txt"), Field::TemperatureDeviation, kExampleGrid);
    ASSERT_EQ(values.cells.size(), 12u);
    EXPECT_EQ(values.cells.front(), 0.001);
    EXPECT_EQ(values.cells.back(), 0.012);
}

TEST(StartingValueExamplesTest, TheVelocityFileIsAGoodFileOfTheXVelocityForTheGridItNames) {
    const HostField<double> values = initial_fields_file::readField<double>(examplePath("x_velocity_for_2x1x1.txt"), Field::VelocityX, kExampleGrid);
    ASSERT_EQ(values.cells.size(), 8u);
    EXPECT_EQ(values.cells.front(), 0.0);
    EXPECT_EQ(values.cells.back(), 0.007);
}

TEST(StartingValueExamplesTest, TheFileWithSectionsGivesEveryFieldItsValuesAndEverySettingCanNameIt) {
    const std::string path = examplePath("every_field_for_2x1x1.txt");
    const initial_fields_file::Contents<double> contents = initial_fields_file::read<double>(path, kExampleGrid);
    EXPECT_EQ(contents.namesOfFieldsSet(), (std::vector<std::string>{"temperature_deviation", "x_velocity", "y_velocity", "z_velocity", "pressure"}));
    for (const Field field : kEveryField) {
        const HostField<double> values = initial_fields_file::readField<double>(path, field, kExampleGrid);
        EXPECT_EQ(values.cells.size(), contents.of(field)->cells.size());
        initial_fields_file::checkField<float>(path, field, kExampleGrid);
    }
}

/// The documents name the files that they say Alex can copy, so that one of them is not left out of the README.
TEST(StartingValueExamplesTest, TheReadmeNamesEveryExampleFile) {
    const std::string readme = shipped_documents::wholeFile(shipped_documents::solverDocumentPath("README_Alex_CFD_ENGINE.md"));
    for (const char* name : {"temperature_deviation_for_2x1x1.txt", "x_velocity_for_2x1x1.txt", "every_field_for_2x1x1.txt"})
        EXPECT_TRUE(contains(readme, std::string("docs/cfdSolver/exampleStartingValues/") + name)) << name;
}
