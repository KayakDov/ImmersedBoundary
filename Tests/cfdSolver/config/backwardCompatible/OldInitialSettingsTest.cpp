/**
 * @file OldInitialSettingsTest.cpp
 * @brief GoogleTest verification, without a GPU, that a configuration file written for the starting-value settings of earlier versions loads as it always did: that each earlier number
 * moves to the setting that took its place, that the earlier file of sections gives each field it has a section for the name of the file, and that what cannot be carried over is
 * refused with a message that names the earlier setting.
 *
 * The earlier settings were `initial_conditions.initial_temperature_deviation_everywhere`, `initial_conditions.initial_pressure_everywhere`,
 * `initial_conditions.read_initial_fields_from_this_file` and `initial_velocity_everywhere.x`, `.y` and `.z`. The settings of the `initial` section are tested in
 * StartingFieldsTest.cpp, and the runs that start from the files in CfdSimulationInitialFieldsTest.cu.
 */
#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "common/TemporaryFile.h"
#include "common/TextChecks.h"
#include "config/SimulationConfig.h"
#include "config/SimulationConfigSchema.h"
#include "setup/StartingFields.h"
#include "setup/StartingValueConfigs.h"
#include "setup/StartingValueFiles.h"

namespace {

using initial_fields_file::Field;
using nlohmann::json;
using starting_fields::valueOf;
using starting_value_configs::sectionText;
using starting_value_files::countOf;
using starting_value_files::section;
using test_files::TemporaryFile;
using test_text::contains;

/// @brief An earlier setting that gave a field a number.
struct EarlierSetting {
    std::string section; ///< The earlier section that held it.
    std::string name;    ///< Its name there.
    Field field;         ///< The field it started.
};

/// @return The five earlier settings that gave a field a number, as the files of earlier versions wrote them.
const std::vector<EarlierSetting>& earlierSettings() {
    static const std::vector<EarlierSetting> table = {
        {"initial_conditions", "initial_temperature_deviation_everywhere", Field::TemperatureDeviation},
        {"initial_conditions", "initial_pressure_everywhere", Field::Pressure},
        {"initial_velocity_everywhere", "x", Field::VelocityX},
        {"initial_velocity_everywhere", "y", Field::VelocityY},
        {"initial_velocity_everywhere", "z", Field::VelocityZ},
    };
    return table;
}

/// @return The configuration that the sections load to, in double precision.
SimulationConfig loadedWith(const std::vector<std::string>& sections) { return starting_value_configs::loaded(sections, "double"); }

/// @return What is wrong with the configuration that the sections make, or "" if it loads.
std::string problemsWith(const std::vector<std::string>& sections) { return starting_value_configs::problemsOf(sections, "double"); }

/// @return The text of the earlier section `initial_conditions` that holds `body`, which is the text of its entries.
std::string conditions(const std::string& body) { return sectionText("initial_conditions", "{ " + body + " }"); }

/// @return The text of the earlier section `initial_velocity_everywhere` that holds `body`, which is the text of its entries.
std::string velocities(const std::string& body) { return sectionText("initial_velocity_everywhere", "{ " + body + " }"); }

/// @return The text of the section `initial` that holds `body`, which is the text of its entries.
std::string initial(const std::string& body) { return sectionText("initial", "{ " + body + " }"); }

/// @return `path` as JSON text, in quotes.
std::string quotedPath(const std::string& path) { return json(path).dump(); }

/// @return A file that has a section for the temperature deviation and one for the pressure, each with as many values as the small grid needs.
std::string temperatureAndPressureSections() {
    return section("temperature_deviation", countOf(Field::TemperatureDeviation), 0) + section("pressure", countOf(Field::Pressure), 0);
}

/// Expects every field of the two configurations to start from the same number or the same file.
void expectTheSameStart(const SimulationConfig& earlier, const SimulationConfig& current) {
    for (const initial_fields_file::FieldName& known : initial_fields_file::fieldNames())
        EXPECT_TRUE(valueOf(earlier, known.field) == valueOf(current, known.field)) << known.name;
}

}  // namespace

// ------------------------------------------------------------------------------------------------------------------
// The numbers
// ------------------------------------------------------------------------------------------------------------------

/// A file of earlier versions and the file of today that says the same load to the same starting values.
TEST(OldInitialSettingsTest, AnEarlierFileMeansWhatTheNewFileThatSaysTheSameMeans) {
    const SimulationConfig earlier = loadedWith({conditions(R"("initial_temperature_deviation_everywhere": 0.25, "initial_pressure_everywhere": 0.5)"), velocities(R"("x": 1, "y": 2, "z": 3)")});
    const SimulationConfig current = loadedWith({initial(R"("temperature_deviation": 0.25, "pressure": 0.5, "velocity": { "x": 1, "y": 2, "z": 3 })")});
    expectTheSameStart(earlier, current);
    EXPECT_EQ(valueOf(earlier, Field::VelocityZ).number(), 3.0) << "the numbers were read, not the defaults";
}

/// Each earlier number starts its own field, and no other.
TEST(OldInitialSettingsTest, EachEarlierSettingStartsTheFieldThatItAlwaysStarted) {
    const SimulationConfig defaults = loadedWith({});
    for (const EarlierSetting& number : earlierSettings()) {
        SCOPED_TRACE(number.section + "." + number.name);
        const SimulationConfig config = loadedWith({sectionText(number.section, "{ \"" + number.name + "\": 0.5 }")});
        for (const initial_fields_file::FieldName& known : initial_fields_file::fieldNames())
            EXPECT_EQ(valueOf(config, known.field).number(), known.field == number.field ? 0.5 : valueOf(defaults, known.field).number()) << known.name;
    }
}

/// An earlier setting for one field and a new setting for another field can stand in the same file.
TEST(OldInitialSettingsTest, AnEarlierSettingAndANewSettingOfAnotherFieldLoadTogether) {
    const SimulationConfig config = loadedWith({conditions(R"("initial_pressure_everywhere": 0.5)"), initial(R"("temperature_deviation": 0.25)")});
    EXPECT_EQ(valueOf(config, Field::Pressure).number(), 0.5);
    EXPECT_EQ(valueOf(config, Field::TemperatureDeviation).number(), 0.25);
}

/// A field that the file gives both ways is refused, and the message names both settings, so that the one to remove is plain.
TEST(OldInitialSettingsTest, AFieldGivenTheEarlierWayAndTheNewWayIsRefusedNamingBothSettings) {
    const std::string message = problemsWith({velocities(R"("x": 1)"), initial(R"("velocity": { "x": 2 })")});
    EXPECT_TRUE(contains(message, "initial_velocity_everywhere.x")) << message;
    EXPECT_TRUE(contains(message, "initial.velocity.x")) << message;
    EXPECT_TRUE(contains(message, "both give the starting value of x_velocity")) << message;
}

/// A note in an earlier section, which is an entry whose name begins with an underscore, is not a setting and does no harm.
TEST(OldInitialSettingsTest, ANoteInAnEarlierSectionIsIgnored) {
    const SimulationConfig config = loadedWith({conditions(R"("_note": "written by hand", "initial_pressure_everywhere": 2)")});
    EXPECT_EQ(valueOf(config, Field::Pressure).number(), 2.0);
}

/// A setting that no earlier version had is refused, as any unknown setting is, and the message says where the starting values are now.
TEST(OldInitialSettingsTest, ASettingThatNoEarlierVersionHadIsRefused) {
    const std::string message = problemsWith({conditions(R"("surprise": 1)")});
    EXPECT_TRUE(contains(message, "\"initial_conditions.surprise\" is not a setting the program knows")) << message;
    EXPECT_TRUE(contains(message, "\"initial\" section")) << message;
}

// ------------------------------------------------------------------------------------------------------------------
// The file of sections
// ------------------------------------------------------------------------------------------------------------------

/// Each field that the earlier file has a section for now names the file, and the number that the earlier file also gave it, which was ignored, is dropped without a word.
TEST(OldInitialSettingsTest, EachFieldThatTheEarlierFileHasASectionForNamesTheFileAndItsEarlierSettingIsDropped) {
    const TemporaryFile file("cfd_old_initial_sections.txt", temperatureAndPressureSections());
    const SimulationConfig config = loadedWith({conditions("\"read_initial_fields_from_this_file\": " + quotedPath(file.path()) +
                                                           R"(, "initial_temperature_deviation_everywhere": 7, "initial_pressure_everywhere": 8)"),
                                                velocities(R"("x": 9)")});
    ASSERT_TRUE(valueOf(config, Field::TemperatureDeviation).isFile());
    EXPECT_EQ(valueOf(config, Field::TemperatureDeviation).fileName(), file.path());
    ASSERT_TRUE(valueOf(config, Field::Pressure).isFile());
    EXPECT_EQ(valueOf(config, Field::Pressure).fileName(), file.path());
    EXPECT_EQ(valueOf(config, Field::VelocityX).number(), 9.0) << "the field that the file has no section for keeps its number";
}

/// A field that the earlier file has no section for starts from its number, or from the constant of the original where the file gives none.
TEST(OldInitialSettingsTest, AFieldThatTheEarlierFileHasNoSectionForStartsFromItsNumberOrItsConstant) {
    const TemporaryFile file("cfd_old_initial_pressure_only.txt", section("pressure", countOf(Field::Pressure), 0));
    const SimulationConfig defaults = loadedWith({});
    const SimulationConfig config = loadedWith({conditions("\"read_initial_fields_from_this_file\": " + quotedPath(file.path())), velocities(R"("y": 4)")});
    EXPECT_TRUE(valueOf(config, Field::Pressure).isFile());
    EXPECT_EQ(valueOf(config, Field::VelocityY).number(), 4.0);
    EXPECT_EQ(valueOf(config, Field::TemperatureDeviation).number(), valueOf(defaults, Field::TemperatureDeviation).number());
}

/// The earlier file setting set to null, which was the way to say that there is no file, sets no field.
TEST(OldInitialSettingsTest, AnEarlierFileSettingThatIsNullSetsNoField) {
    const SimulationConfig config = loadedWith({conditions(R"("read_initial_fields_from_this_file": null, "initial_pressure_everywhere": 0.5)")});
    EXPECT_FALSE(valueOf(config, Field::Pressure).isFile());
    EXPECT_EQ(valueOf(config, Field::Pressure).number(), 0.5);
}

/// The earlier file setting was text or null; anything else is refused, naming the earlier setting.
TEST(OldInitialSettingsTest, AnEarlierFileSettingThatIsNeitherTextNorNullIsRefused) {
    const std::string message = problemsWith({conditions(R"("read_initial_fields_from_this_file": 5)")});
    EXPECT_TRUE(contains(message, "initial_conditions.read_initial_fields_from_this_file must be text in quotes, or null")) << message;
}

/// A file that cannot be opened is refused, and the message begins with the earlier setting that named it.
TEST(OldInitialSettingsTest, AnEarlierFileThatCannotBeOpenedIsRefusedUnderItsEarlierName) {
    const std::string message = problemsWith({conditions("\"read_initial_fields_from_this_file\": " + quotedPath(testing::TempDir() + "cfd_old_initial_missing.txt"))});
    EXPECT_TRUE(contains(message, "initial_conditions.read_initial_fields_from_this_file: ")) << message;
    EXPECT_TRUE(contains(message, "cannot open")) << message;
}

/// A file with no section sets no field, which is a mistake that the message names.
TEST(OldInitialSettingsTest, AnEarlierFileThatHasNoSectionIsRefusedUnderItsEarlierName) {
    const TemporaryFile file("cfd_old_initial_no_section.txt", "# nothing here\n");
    const std::string message = problemsWith({conditions("\"read_initial_fields_from_this_file\": " + quotedPath(file.path()))});
    EXPECT_TRUE(contains(message, "initial_conditions.read_initial_fields_from_this_file: ")) << message;
    EXPECT_TRUE(contains(message, "sets no field")) << message;
}

/// The file that the earlier setting named is checked against the grid like a file named in the new section, under the new setting.
TEST(OldInitialSettingsTest, TheFileOfAnEarlierSettingIsCheckedAgainstTheGridUnderTheNewSetting) {
    const TemporaryFile file("cfd_old_initial_too_short.txt", section("temperature_deviation", 5, 0));
    const std::string message = problemsWith({conditions("\"read_initial_fields_from_this_file\": " + quotedPath(file.path()))});
    EXPECT_TRUE(contains(message, "initial.temperature_deviation")) << message;
    EXPECT_TRUE(contains(message, std::to_string(countOf(Field::TemperatureDeviation)))) << message;
}

// ------------------------------------------------------------------------------------------------------------------
// What is not a section
// ------------------------------------------------------------------------------------------------------------------

/// An earlier section that is not a section is left for the loader, which refuses it as it refuses any entry that is not a section.
TEST(OldInitialSettingsTest, AnEarlierSectionThatIsNotASectionIsLeftToTheLoader) {
    const std::string message = problemsWith({sectionText("initial_conditions", "5")});
    EXPECT_TRUE(contains(message, "initial_conditions")) << message;
}

/// When the new section is not a section, the earlier settings cannot be moved into it, and the message says so.
TEST(OldInitialSettingsTest, EarlierSettingsCannotMoveIntoANewSectionThatIsNotASection) {
    const std::string message = problemsWith({sectionText("initial", "5"), conditions(R"("initial_pressure_everywhere": 1)")});
    EXPECT_TRUE(contains(message, "\"initial\" must be a section")) << message;
}

// ------------------------------------------------------------------------------------------------------------------
// What the rest of the program sees
// ------------------------------------------------------------------------------------------------------------------

/// The settings that the file gave are recorded under their new names, so that the documents and the checks know only the new ones.
TEST(OldInitialSettingsTest, TheSettingsThatTheFileGaveAreRecordedUnderTheirNewNames) {
    const config_schema::LoadedConfig config = config_schema::loadConfig(
        starting_value_configs::configWith({conditions(R"("initial_pressure_everywhere": 0.5)"), velocities(R"("x": 1)")}, "double"), "the test");
    EXPECT_TRUE(config.settingsGivenByFile.count("initial.pressure"));
    EXPECT_TRUE(config.settingsGivenByFile.count("initial.velocity.x"));
    for (const EarlierSetting& number : earlierSettings()) EXPECT_FALSE(config.settingsGivenByFile.count(number.section + "." + number.name)) << number.name;
}

/// The schema, and so the documents that it makes, know none of the earlier sections or settings.
TEST(OldInitialSettingsTest, TheSchemaKnowsNoneOfTheEarlierSectionsAndSettings) {
    EXPECT_EQ(config_schema::findSection("initial_conditions"), nullptr);
    EXPECT_EQ(config_schema::findSection("initial_velocity_everywhere"), nullptr);
    for (const EarlierSetting& number : earlierSettings()) EXPECT_EQ(config_schema::findSetting(number.section, number.name), nullptr) << number.name;
    EXPECT_EQ(config_schema::findSetting("initial_conditions", "read_initial_fields_from_this_file"), nullptr);
}
