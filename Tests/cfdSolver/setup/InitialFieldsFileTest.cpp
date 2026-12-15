/**
 * @file InitialFieldsFileTest.cpp
 * @brief GoogleTest verification of initial_conditions.read_initial_fields_from_this_file, without a GPU: that the reader of the file
 * (initial_fields_file::read) hands over each field's values in the order and the extents the program stores them in, and that every way
 * a file can be wrong is refused with a message that names the file, the line and what the grid needs; and that the setting is
 * optional, is checked when the configuration is loaded, and cannot be combined with a restart file.
 *
 * The grid of the tests is 2 x 3 x 4 intervals, which gives each kind of field a different number of cells, so that a field read as
 * another is noticed by its count: 60 for the temperature deviation and the pressure, 40 for the x velocity, 45 for the y velocity
 * and 48 for the z velocity. The runs that start from such a file are in CfdSimulationInitialFieldsTest.cu.
 */
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>

#include "SimulationConfig.h"
#include "SimulationConfigSchema.h"
#include "setup/InitialFieldsFile.h"

namespace {

using initial_fields_file::Contents;
using initial_fields_file::Field;

/// @brief A file in the temporary directory that is removed when the object goes.
class InitialFieldsTestFile {
public:
    /// @param name The file's name inside the temporary directory.
    /// @param text What the file holds.
    InitialFieldsTestFile(const std::string& name, const std::string& text) : path_(testing::TempDir() + name) {
        std::ofstream file(path_, std::ios::binary);
        file << text;
    }
    ~InitialFieldsTestFile() { std::remove(path_.c_str()); }
    InitialFieldsTestFile(const InitialFieldsTestFile&) = delete;
    InitialFieldsTestFile& operator=(const InitialFieldsTestFile&) = delete;

    /// @return The file's path.
    const std::string& path() const { return path_; }

private:
    std::string path_;
};

const StaggeredGrid kGrid(XYZ<int>(2, 3, 4));
constexpr size_t kCentred = 3 * 4 * 5;   ///< Cells of the temperature deviation and the pressure: (Nx+1) x (Ny+1) x (Nz+1).
constexpr size_t kVelocityX = 2 * 4 * 5; ///< Nx x (Ny+1) x (Nz+1).
constexpr size_t kVelocityY = 3 * 3 * 5; ///< (Nx+1) x Ny x (Nz+1).
constexpr size_t kVelocityZ = 3 * 4 * 4; ///< (Nx+1) x (Ny+1) x Nz.

/// @return A section that begins with `name`, and then holds `count` values that increase by 1 from `first`, five to a line.
std::string section(const std::string& name, size_t count, double first) {
    std::string text = name + "\n";
    for (size_t i = 0; i < count; ++i) text += std::to_string(first + (double)i) + (i % 5 == 4 ? "\n" : " ");
    return text + "\n";
}

const std::string kTemperature = section("temperature_deviation", kCentred, 0);
const std::string kXVelocity = section("x_velocity", kVelocityX, 100);
const std::string kYVelocity = section("y_velocity", kVelocityY, 200);
const std::string kZVelocity = section("z_velocity", kVelocityZ, 300);
const std::string kPressure = section("pressure", kCentred, 400);
const std::string kEveryField = kTemperature + kXVelocity + kYVelocity + kZVelocity + kPressure;

/// @return The message of the error that reading `text` as a file for the 2 x 3 x 4 grid throws, or "" if it throws none.
std::string errorOf(const std::string& text) {
    const InitialFieldsTestFile file("cfd_initial_fields_test.txt", text);
    try {
        initial_fields_file::read<double>(file.path(), kGrid);
    } catch (const std::runtime_error& error) {
        return error.what();
    }
    return "";
}

/// @return The message of the error that checking `text` throws, or "" if it throws none.
std::string checkErrorOf(const std::string& text) {
    const InitialFieldsTestFile file("cfd_initial_fields_test.txt", text);
    try {
        initial_fields_file::check<double>(file.path(), kGrid);
    } catch (const std::runtime_error& error) {
        return error.what();
    }
    return "";
}

/// @return The number of lines in `text`, each ended by a line end.
size_t linesIn(const std::string& text) { return (size_t)std::count(text.begin(), text.end(), '\n'); }

/// @return Whether `text` contains `part`.
bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

/// @return Whether the field holds the values first, first + 1, first + 2, ... in that order, and has these extents.
::testing::AssertionResult holdsRamp(const std::optional<HostField<double>>& field, const XYZ<int>& extents, double first) {
    if (!field) return ::testing::AssertionFailure() << "the field was not read";
    if (field->extents.x != extents.x || field->extents.y != extents.y || field->extents.z != extents.z)
        return ::testing::AssertionFailure() << "extents " << field->extents << ", expected " << extents;
    if (field->cells.size() != (size_t)extents.x * (size_t)extents.y * (size_t)extents.z)
        return ::testing::AssertionFailure() << field->cells.size() << " cells for extents " << extents;
    for (size_t i = 0; i < field->cells.size(); ++i)
        if (field->cells[i] != first + (double)i) return ::testing::AssertionFailure() << "cell " << i << " holds " << field->cells[i] << ", expected " << first + (double)i;
    return ::testing::AssertionSuccess();
}

} // namespace

// ------------------------------------------------------------------------------------------------------------------
// The reader
// ------------------------------------------------------------------------------------------------------------------

/**
 * Each field comes back with the extents the program stores it with and its values in the order of the file, which is x fastest. The
 * extents are one more than the intervals along every axis, except for a velocity component along its own axis.
 */
TEST(InitialFieldsFileTest, EveryFieldComesBackWithTheExtentsTheProgramStoresItInAndItsValuesInTheOrderOfTheFile) {
    const InitialFieldsTestFile file("cfd_initial_fields_every.txt", kEveryField);
    const Contents<double> contents = initial_fields_file::read<double>(file.path(), kGrid);
    EXPECT_TRUE(holdsRamp(contents.temperature, XYZ<int>(3, 4, 5), 0));
    EXPECT_TRUE(holdsRamp(contents.velocity[0], XYZ<int>(2, 4, 5), 100));
    EXPECT_TRUE(holdsRamp(contents.velocity[1], XYZ<int>(3, 3, 5), 200));
    EXPECT_TRUE(holdsRamp(contents.velocity[2], XYZ<int>(3, 4, 4), 300));
    EXPECT_TRUE(holdsRamp(contents.pressure, XYZ<int>(3, 4, 5), 400));
    EXPECT_EQ(contents.namesOfFieldsSet(), (std::vector<std::string>{"temperature_deviation", "x_velocity", "y_velocity", "z_velocity", "pressure"}));
}

TEST(InitialFieldsFileTest, TheExtentsAreWhatTheGridSaysEachFieldHas) {
    for (const Field field : {Field::TemperatureDeviation, Field::VelocityX, Field::VelocityY, Field::VelocityZ, Field::Pressure}) {
        const XYZ<int> extents = initial_fields_file::extentsOf(field, kGrid);
        const XYZ<int> expected = field == Field::VelocityX   ? kGrid.velocity(0)
                                  : field == Field::VelocityY ? kGrid.velocity(1)
                                  : field == Field::VelocityZ ? kGrid.velocity(2)
                                                              : kGrid.cellCentred();
        EXPECT_EQ(extents.x, expected.x);
        EXPECT_EQ(extents.y, expected.y);
        EXPECT_EQ(extents.z, expected.z);
    }
    EXPECT_EQ(kCentred, 60u);
    EXPECT_EQ(kVelocityX + kVelocityY + kVelocityZ, 133u);
}

/**
 * Sections come in any order, names in any case of letters and by the original's variables, values may be separated by spaces, tabs,
 * commas and any kind of line end, and may share the line of the name; # begins a comment; and a Fortran exponent is read.
 */
TEST(InitialFieldsFileTest, SectionsComeInAnyOrderWithAliasesCommentsCommasTabsAndWindowsLineEnds) {
    std::string reversed;
    reversed += "# the fields, in the reverse of the usual order\r\n";
    reversed += "PRS " + section("", kCentred, 400).substr(1);
    reversed += "Vmz,\t" + section("", kVelocityZ, 300).substr(1);
    reversed += "velocity.y   # a comment after a name\r\n" + section("", kVelocityY, 200).substr(1);
    reversed += "X_VELOCITY\r\n" + section("", kVelocityX, 100).substr(1);
    reversed += "Tmpr\n" + section("", kCentred, 0).substr(1);
    const InitialFieldsTestFile file("cfd_initial_fields_reversed.txt", reversed);
    const Contents<double> contents = initial_fields_file::read<double>(file.path(), kGrid);
    EXPECT_TRUE(holdsRamp(contents.temperature, XYZ<int>(3, 4, 5), 0));
    EXPECT_TRUE(holdsRamp(contents.velocity[0], XYZ<int>(2, 4, 5), 100));
    EXPECT_TRUE(holdsRamp(contents.velocity[1], XYZ<int>(3, 3, 5), 200));
    EXPECT_TRUE(holdsRamp(contents.velocity[2], XYZ<int>(3, 4, 4), 300));
    EXPECT_TRUE(holdsRamp(contents.pressure, XYZ<int>(3, 4, 5), 400));
    EXPECT_EQ(contents.namesOfFieldsSet(), (std::vector<std::string>{"temperature_deviation", "x_velocity", "y_velocity", "z_velocity", "pressure"}))
        << "the names are reported in the documentation's order, whatever the order of the file";
}

/// Every alias names its own field, and this list has a line for each of them.
TEST(InitialFieldsFileTest, EveryAliasNamesItsOwnField) {
    const std::vector<std::pair<std::string, Field>> aliases = {{"tmpr", Field::TemperatureDeviation}, {"vmx", Field::VelocityX},  {"velocity.x", Field::VelocityX},
                                                                {"vmy", Field::VelocityY},             {"velocity.y", Field::VelocityY}, {"vmz", Field::VelocityZ},
                                                                {"velocity.z", Field::VelocityZ},      {"prs", Field::Pressure}};
    size_t accepted = 0;
    for (const initial_fields_file::FieldName& known : initial_fields_file::fieldNames()) accepted += known.aliases.size();
    EXPECT_EQ(aliases.size(), accepted) << "an alias that the reader accepts has no line in this test";
    for (const auto& [alias, field] : aliases) {
        SCOPED_TRACE(alias);
        const XYZ<int> extents = initial_fields_file::extentsOf(field, kGrid);
        const size_t count = (size_t)extents.x * (size_t)extents.y * (size_t)extents.z;
        const InitialFieldsTestFile file("cfd_initial_fields_alias.txt", section(alias, count, 5));
        const Contents<double> contents = initial_fields_file::read<double>(file.path(), kGrid);
        EXPECT_EQ(contents.namesOfFieldsSet().size(), 1u);
        EXPECT_TRUE(contents.of(field).has_value());
    }
}

TEST(InitialFieldsFileTest, ACommaOrACommentEndsANumberWithoutASpaceAndFortranExponentsAreRead) {
    std::string text = "pressure\n1.5D-3,2d2 -1.0D+00\t.5E1#7 8 9\n";
    for (size_t i = 4; i < kCentred; ++i) text += "0 ";
    const InitialFieldsTestFile file("cfd_initial_fields_numbers.txt", text);
    const Contents<double> contents = initial_fields_file::read<double>(file.path(), kGrid);
    ASSERT_TRUE(contents.pressure.has_value());
    EXPECT_DOUBLE_EQ(contents.pressure->cells[0], 0.0015);
    EXPECT_DOUBLE_EQ(contents.pressure->cells[1], 200.0);
    EXPECT_DOUBLE_EQ(contents.pressure->cells[2], -1.0);
    EXPECT_DOUBLE_EQ(contents.pressure->cells[3], 5.0) << "the 7 8 9 after the # is a comment";
}

/// A file may set only some of the fields; the others are absent, which is what makes them start from their constants.
TEST(InitialFieldsFileTest, AFieldTheFileLeavesOutIsAbsent) {
    const InitialFieldsTestFile file("cfd_initial_fields_partial.txt", kZVelocity + kTemperature);
    const Contents<double> contents = initial_fields_file::read<double>(file.path(), kGrid);
    EXPECT_TRUE(contents.temperature.has_value());
    EXPECT_FALSE(contents.velocity[0].has_value());
    EXPECT_FALSE(contents.velocity[1].has_value());
    EXPECT_TRUE(contents.velocity[2].has_value());
    EXPECT_FALSE(contents.pressure.has_value());
    EXPECT_EQ(contents.namesOfFieldsSet(), (std::vector<std::string>{"temperature_deviation", "z_velocity"}));
}

/// A single precision run holds the values in 32 bits; each is the double precision number rounded, and a double precision run keeps it whole.
TEST(InitialFieldsFileTest, ASinglePrecisionReadRoundsEachNumberAndADoublePrecisionReadKeepsIt) {
    std::string text = "pressure 0.1 1e-8 123456789.123 ";
    for (size_t i = 3; i < kCentred; ++i) text += "0 ";
    const InitialFieldsTestFile file("cfd_initial_fields_rounding.txt", text);
    const Contents<float> single = initial_fields_file::read<float>(file.path(), kGrid);
    const Contents<double> exact = initial_fields_file::read<double>(file.path(), kGrid);
    ASSERT_TRUE(single.pressure.has_value());
    ASSERT_TRUE(exact.pressure.has_value());
    EXPECT_EQ(exact.pressure->cells[0], 0.1);
    EXPECT_EQ(single.pressure->cells[0], 0.1f);
    EXPECT_EQ(single.pressure->cells[1], 1e-8f);
    EXPECT_EQ(single.pressure->cells[2], 123456789.123f);
    EXPECT_NE((double)single.pressure->cells[0], exact.pressure->cells[0]) << "0.1 is not exactly representable in 32 bits";
}

TEST(InitialFieldsFileTest, ALongLineHoldingAWholeFieldIsRead) {
    std::string text = "temperature_deviation ";
    for (size_t i = 0; i < kCentred; ++i) text += std::to_string((double)i) + ", ";
    const InitialFieldsTestFile file("cfd_initial_fields_oneline.txt", text);
    EXPECT_TRUE(holdsRamp(initial_fields_file::read<double>(file.path(), kGrid).temperature, XYZ<int>(3, 4, 5), 0));
}

// ------------------------------------------------------------------------------------------------------------------
// Refusals
// ------------------------------------------------------------------------------------------------------------------

TEST(InitialFieldsFileTest, AGoodFileIsAccepted) {
    EXPECT_EQ(errorOf(kEveryField), "");
    EXPECT_EQ(checkErrorOf(kEveryField), "");
    EXPECT_EQ(errorOf(kPressure), "") << "one field is enough";
}

TEST(InitialFieldsFileTest, AFileThatCannotBeOpenedIsNamed) {
    try {
        initial_fields_file::read<double>(testing::TempDir() + "cfd_initial_fields_no_such_file.txt", kGrid);
        FAIL() << "expected an error";
    } catch (const std::runtime_error& error) {
        EXPECT_TRUE(contains(error.what(), "cannot open the initial fields file")) << error.what();
        EXPECT_TRUE(contains(error.what(), "cfd_initial_fields_no_such_file.txt")) << error.what();
    }
}

TEST(InitialFieldsFileTest, AFileThatSetsNoFieldIsRefusedWhetherItIsEmptyOrHoldsOnlyComments) {
    for (const std::string& text : {std::string(""), std::string("\n\n"), std::string("# nothing here\n   # nor here\n")}) {
        const std::string message = errorOf(text);
        EXPECT_TRUE(contains(message, "sets no field")) << "[" << text << "] " << message;
        EXPECT_TRUE(contains(message, "temperature_deviation")) << "the message lists the names: " << message;
    }
}

TEST(InitialFieldsFileTest, ANumberBeforeTheFirstFieldNameIsRefusedAtItsLine) {
    const std::string message = errorOf("# first\n0.5\n" + kEveryField);
    EXPECT_TRUE(contains(message, "line 2")) << message;
    EXPECT_TRUE(contains(message, "\"0.5\" comes before the first field name")) << message;
    EXPECT_TRUE(contains(message, "temperature_deviation, x_velocity, y_velocity, z_velocity or pressure")) << "the message lists every name: " << message;
}

/// "temperature" is not accepted for the deviation on purpose, so that nobody hands the program a temperature that it takes for a deviation.
TEST(InitialFieldsFileTest, AWordThatIsNeitherANumberNorAFieldNameIsRefusedAtItsLineAndTheNamesAreListed) {
    const std::string message = errorOf(kTemperature + "\ntemperature\n 1 2 3\n");
    EXPECT_TRUE(contains(message, "line " + std::to_string(linesIn(kTemperature + "\n") + 1) + ": \"temperature\" is neither a number nor the name of a field")) << message;
    EXPECT_TRUE(contains(message, "The fields are temperature_deviation, x_velocity")) << message;
    EXPECT_TRUE(contains(errorOf("pressure\n0.1x\n"), "\"0.1x\"")) << "a number with a letter after it";
    EXPECT_TRUE(contains(errorOf("pressure\n1.2.3\n"), "\"1.2.3\""));
    EXPECT_TRUE(contains(errorOf("pressure\n--5\n"), "\"--5\""));
    EXPECT_TRUE(contains(errorOf("pressure\n1e\n"), "\"1e\"")) << "an exponent with no digits";
    EXPECT_TRUE(contains(errorOf("pressure\n1.5d\n"), "\"1.5d\""));
    EXPECT_TRUE(contains(errorOf("pressure\nd\n"), "\"d\""));
    EXPECT_TRUE(contains(errorOf("pressure\n+\n"), "\"+\""));
}

TEST(InitialFieldsFileTest, AValueThatIsNotFiniteIsRefusedAtItsLine) {
    for (const std::string& word : {std::string("nan"), std::string("NaN"), std::string("inf"), std::string("-inf"), std::string("Infinity"), std::string("1e999")}) {
        const std::string message = errorOf("pressure\n0 0 " + word + " 0\n");
        EXPECT_TRUE(contains(message, "line 2")) << word << ": " << message;
        EXPECT_TRUE(contains(message, "\"" + word + "\" is not a finite number")) << message;
    }
}

TEST(InitialFieldsFileTest, ANumberThatSinglePrecisionCannotHoldIsRefusedInASinglePrecisionRunOnly) {
    std::string text = "pressure 1e39 ";
    for (size_t i = 1; i < kCentred; ++i) text += "0 ";
    const InitialFieldsTestFile file("cfd_initial_fields_large.txt", text);
    EXPECT_NO_THROW(initial_fields_file::read<double>(file.path(), kGrid));
    EXPECT_NO_THROW(initial_fields_file::check<double>(file.path(), kGrid));
    for (const bool reading : {true, false}) {
        try {
            if (reading) initial_fields_file::read<float>(file.path(), kGrid);
            else initial_fields_file::check<float>(file.path(), kGrid);
            FAIL() << "expected an error";
        } catch (const std::runtime_error& error) {
            EXPECT_TRUE(contains(error.what(), "line 1")) << error.what();
            EXPECT_TRUE(contains(error.what(), "\"1e39\" is too large for single precision")) << error.what();
        }
    }
}

TEST(InitialFieldsFileTest, AFieldGivenTwiceIsRefusedAtTheSecondAndTheFirstIsNamed) {
    const size_t firstPressure = linesIn(kTemperature + kXVelocity + kYVelocity + kZVelocity) + 1;
    const size_t secondPressure = linesIn(kEveryField + "\n") + 1;
    const std::string message = errorOf(kEveryField + "\n" + kPressure);
    EXPECT_TRUE(contains(message, "line " + std::to_string(secondPressure) + ": pressure is given twice; its first section begins at line " + std::to_string(firstPressure) + "."))
        << message;
    const std::string byAlias = errorOf(kXVelocity + "vmx\n");
    EXPECT_TRUE(contains(byAlias, "x_velocity is given twice; its first section begins at line 1")) << "an alias is the same field: " << byAlias;
}

TEST(InitialFieldsFileTest, ATooShortFieldIsRefusedAtTheLineItBeginsAndTheCountTheGridNeedsIsGiven) {
    const std::string message = errorOf(section("x_velocity", kVelocityX - 1, 0) + kPressure);
    EXPECT_TRUE(contains(message, "line 1: the section x_velocity, which begins here, has 39 values")) << message;
    EXPECT_TRUE(contains(message, "x_velocity needs Nx x (Ny+1) x (Nz+1) = 2 x 4 x 5 = 40 values on a grid of 2 x 3 x 4 intervals")) << message;
    EXPECT_TRUE(contains(errorOf(section("y_velocity", kVelocityY - 1, 0)), "(Nx+1) x Ny x (Nz+1) = 3 x 3 x 5 = 45 values")) << "the y velocity is staggered along y";
    EXPECT_TRUE(contains(errorOf(section("z_velocity", kVelocityZ - 1, 0)), "(Nx+1) x (Ny+1) x Nz = 3 x 4 x 4 = 48 values")) << "the z velocity is staggered along z";
    EXPECT_TRUE(contains(errorOf(section("temperature_deviation", kCentred - 1, 0)), "(Nx+1) x (Ny+1) x (Nz+1) = 3 x 4 x 5 = 60 values"));
    EXPECT_TRUE(contains(errorOf("pressure\n"), "has 0 values")) << "a name with no values";
    EXPECT_TRUE(contains(errorOf("pressure\nx_velocity\n"), "the section pressure, which begins here, has 0 values")) << "a name followed by another name";
}

TEST(InitialFieldsFileTest, ATooLongFieldIsRefusedAtTheFirstValueBeyondItsCountAndAMissingNameIsSuggested) {
    const std::string message = errorOf(section("x_velocity", kVelocityX + 1, 0));
    EXPECT_TRUE(contains(message, "x_velocity already has all the values it needs, and this is one more")) << message;
    EXPECT_TRUE(contains(message, "x_velocity needs Nx x (Ny+1) x (Nz+1) = 2 x 4 x 5 = 40 values")) << message;
    EXPECT_TRUE(contains(message, "a line that names that field must come before it")) << "the usual cause is a forgotten name: " << message;
    EXPECT_TRUE(contains(message, "line " + std::to_string(2 + kVelocityX / 5) + ": ")) << "the name is on line 1 and five values go on each line after it, so value 41 is on line 10: " << message;
}

TEST(InitialFieldsFileTest, AFieldGivenTheValuesOfAnotherFieldIsCaughtByItsCount) {
    EXPECT_NE(errorOf(section("x_velocity", kVelocityY, 0)), "");
    EXPECT_NE(errorOf(section("y_velocity", kVelocityZ, 0)), "");
    EXPECT_NE(errorOf(section("z_velocity", kVelocityX, 0)), "");
    EXPECT_NE(errorOf(section("pressure", kVelocityX, 0)), "");
}

/// check() must refuse exactly what read() refuses, in the same words, since the configuration is checked with it and the run reads with the other.
TEST(InitialFieldsFileTest, CheckingAFileGivesTheMessageThatReadingItWould) {
    const std::vector<std::string> bad = {"",
                                          "0.5\n" + kEveryField,
                                          kPressure + "temperature\n",
                                          kPressure + "pressure\n",
                                          section("x_velocity", kVelocityX - 1, 0),
                                          section("x_velocity", kVelocityX + 1, 0),
                                          "pressure\nnan\n",
                                          "pressure\n1.2.3\n"};
    for (const std::string& text : bad) {
        SCOPED_TRACE(text);
        EXPECT_NE(errorOf(text), "");
        EXPECT_EQ(errorOf(text), checkErrorOf(text));
    }
}

// ------------------------------------------------------------------------------------------------------------------
// The names, and what the documentation says of them
// ------------------------------------------------------------------------------------------------------------------

TEST(InitialFieldsFileTest, NoNameIsUsedByTwoFieldsAndEveryNameIsInLowerCase) {
    std::set<std::string> seen;
    ASSERT_EQ(initial_fields_file::fieldNames().size(), 5u);
    for (const initial_fields_file::FieldName& known : initial_fields_file::fieldNames()) {
        std::vector<std::string> names = known.aliases;
        names.push_back(known.name);
        for (const std::string& name : names) {
            EXPECT_TRUE(seen.insert(name).second) << name << " names two fields";
            for (const char c : name) EXPECT_TRUE(std::islower((unsigned char)c) || std::isdigit((unsigned char)c) || c == '_' || c == '.') << name;
        }
    }
}

/// The documentation is what Alex writes his file from, so it must name every field and every alias the reader accepts, and no name that it does not.
TEST(InitialFieldsFileTest, TheDocumentationNamesEveryFieldAndEveryAliasTheReaderAccepts) {
    const config_schema::Setting* setting = config_schema::findSetting("initial_conditions", "read_initial_fields_from_this_file");
    ASSERT_NE(setting, nullptr);
    for (const initial_fields_file::FieldName& known : initial_fields_file::fieldNames()) {
        EXPECT_TRUE(contains(setting->details, known.name)) << known.name;
        for (const std::string& alias : known.aliases) EXPECT_TRUE(contains(setting->details, alias)) << alias;
    }
    EXPECT_FALSE(contains(setting->details, "(temperature,")) << "the plain word temperature is deliberately not a field name";
}

/**
 * The example that the documentation gives is a file for a grid of 2 x 1 x 1 intervals. It must be a good file for that grid, with
 * the counts that the text says, or Alex copies something that the program refuses.
 */
TEST(InitialFieldsFileTest, TheExampleInTheDocumentationIsAGoodFileForTheGridItNames) {
    const config_schema::Setting* setting = config_schema::findSetting("initial_conditions", "read_initial_fields_from_this_file");
    ASSERT_NE(setting, nullptr);
    const size_t begin = setting->details.find("    # the temperature deviation");
    ASSERT_NE(begin, std::string::npos) << "the example block is missing from the documentation";
    std::string example = setting->details.substr(begin);
    const InitialFieldsTestFile file("cfd_initial_fields_documentation_example.txt", example);
    const StaggeredGrid grid(XYZ<int>(2, 1, 1));
    const Contents<double> contents = initial_fields_file::read<double>(file.path(), grid);
    ASSERT_TRUE(contents.temperature.has_value());
    EXPECT_EQ(contents.temperature->cells.size(), 12u);
    EXPECT_EQ(contents.temperature->cells.front(), 0.001);
    EXPECT_EQ(contents.temperature->cells.back(), 0.012);
    ASSERT_TRUE(contents.velocity[0].has_value());
    EXPECT_EQ(contents.velocity[0]->cells.size(), 8u);
    EXPECT_EQ(contents.namesOfFieldsSet(), (std::vector<std::string>{"temperature_deviation", "x_velocity"}));
}

/// The example is shown as written, line by line, in `--explain`; every other paragraph is still reflowed.
TEST(InitialFieldsFileTest, AnIndentedParagraphOfTheDocumentationIsShownAsWrittenAndTheOthersAreStillWrapped) {
    EXPECT_EQ(config_schema::wrapText("Example:\n\n    a   b\n      c # d\n\nand  after", 80, "  "), "  Example:\n\n      a   b\n        c # d\n\n  and after\n");
    EXPECT_EQ(config_schema::wrapText("    one\n\n    two", 80, ""), "    one\n\n    two\n");
    EXPECT_EQ(config_schema::wrapText("  not four spaces  and a long line", 10, ""), "not four\nspaces and\na long\nline\n") << "two spaces do not make a block";
    EXPECT_EQ(config_schema::wrapText("    one\ntwo", 80, ""), "one two\n") << "a paragraph with one line that is not indented is text";
    EXPECT_EQ(config_schema::wrapText("    one   \n    \n    two", 80, ">"), ">    one\n>\n>    two\n") << "trailing spaces are dropped; a blank line inside a block stays";
}

// ------------------------------------------------------------------------------------------------------------------
// The setting
// ------------------------------------------------------------------------------------------------------------------

namespace {

/// @return A configuration of the 2 x 3 x 4 grid with `initialSection` as the text of its initial_conditions section (empty for none), `restartSection` as that of its restart section (empty for none) and `precision`.
std::string configWith(const std::string& initialSection, const std::string& restartSection, const std::string& precision) {
    return std::string(R"({
  "grid_length": { "x": 2, "y": 3, "z": 4 },
  "physics": { "aspect_ratio": 1.0, "width_ratio": 1.0, "grashof": 1000.0, "prandtl": 0.054, "hartmann": 10.0 },
  "numerics": { "total_time": 0.01, "floating_point_precision": ")") +
           precision + R"(" },
  "temperature_boundary": { "x1": "dirichlet", "x2": "dirichlet", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" },
  "electric_potential_boundary": { "x1": "neumann", "x2": "neumann", "y1": "neumann", "y2": "neumann", "z1": "neumann", "z2": "neumann" })" +
           (initialSection.empty() ? "" : ",\n  \"initial_conditions\": " + initialSection) + (restartSection.empty() ? "" : ",\n  \"restart\": " + restartSection) + "\n}";
}

/// @return A section that names `path` as the initial fields file.
std::string namingFile(const std::string& path) { return "{ \"read_initial_fields_from_this_file\": \"" + path + "\" }"; }

/// @return What loading the configuration says is wrong with it, or "" if it loads.
std::string problemsOf(const std::string& initialSection, const std::string& restartSection = "", const std::string& precision = "double") {
    try {
        SimulationConfig::loadFromText(configWith(initialSection, restartSection, precision), "the test");
    } catch (const std::runtime_error& error) {
        return error.what();
    }
    return "";
}

} // namespace

TEST(InitialFieldsFileConfigTest, WithoutTheSettingEveryFieldStartsFromItsConstantAndTheSettingIsOptional) {
    const SimulationConfig config = SimulationConfig::loadFromText(configWith("", "", "double"), "the test");
    EXPECT_FALSE(config.initialFieldsFile.has_value());
    const config_schema::Setting* setting = config_schema::findSetting("initial_conditions", "read_initial_fields_from_this_file");
    ASSERT_NE(setting, nullptr);
    EXPECT_FALSE(setting->isRequired);
    EXPECT_TRUE(setting->mayBeNull);
    EXPECT_TRUE(setting->valueOf(config).is_null());
    const SimulationConfig explicitNull = SimulationConfig::loadFromText(configWith(R"({ "read_initial_fields_from_this_file": null })", "", "double"), "the test");
    EXPECT_FALSE(explicitNull.initialFieldsFile.has_value());
}

TEST(InitialFieldsFileConfigTest, ANamedFileThatIsGoodLoadsAndItsPathIsKept) {
    const InitialFieldsTestFile file("cfd_initial_fields_config_good.txt", kEveryField);
    const SimulationConfig config = SimulationConfig::loadFromText(configWith(namingFile(file.path()), "", "double"), "the test");
    ASSERT_TRUE(config.initialFieldsFile.has_value());
    EXPECT_EQ(*config.initialFieldsFile, file.path());
    EXPECT_EQ(config.initialPressure, 1e-6) << "the constants are still there, for the fields the file leaves out";
}

/// The file is read when the configuration is loaded, so a wrong file stops the run before a GPU is touched, and checking the file says so.
TEST(InitialFieldsFileConfigTest, AFileThatIsWrongIsReportedAtLoadingWithTheSettingTheFileAndTheLine) {
    const InitialFieldsTestFile tooShort("cfd_initial_fields_config_short.txt", section("x_velocity", kVelocityX - 1, 0));
    const std::string message = problemsOf(namingFile(tooShort.path()));
    EXPECT_TRUE(contains(message, "initial_conditions.read_initial_fields_from_this_file: ")) << message;
    EXPECT_TRUE(contains(message, tooShort.path() + ", line 1: the section x_velocity")) << message;
    EXPECT_TRUE(contains(message, "2 x 4 x 5 = 40 values on a grid of 2 x 3 x 4 intervals")) << "the grid of the configuration, not another: " << message;

    const std::string missing = problemsOf(namingFile(testing::TempDir() + "cfd_initial_fields_config_missing.txt"));
    EXPECT_TRUE(contains(missing, "initial_conditions.read_initial_fields_from_this_file: cannot open the initial fields file")) << missing;
}

/// A file written for another grid has other counts, and is refused by them.
TEST(InitialFieldsFileConfigTest, AFileWrittenForAnotherGridIsRefused) {
    std::string forTheCubeOfTwo;
    const StaggeredGrid other(XYZ<int>(2, 2, 2));
    for (const initial_fields_file::FieldName& known : initial_fields_file::fieldNames()) {
        const XYZ<int> extents = initial_fields_file::extentsOf(known.field, other);
        forTheCubeOfTwo += section(known.name, (size_t)extents.x * (size_t)extents.y * (size_t)extents.z, 0);
    }
    const InitialFieldsTestFile file("cfd_initial_fields_config_other_grid.txt", forTheCubeOfTwo);
    EXPECT_NE(problemsOf(namingFile(file.path())), "");
}

TEST(InitialFieldsFileConfigTest, AFileCannotBeCombinedWithARestartFile) {
    const InitialFieldsTestFile file("cfd_initial_fields_config_restart.txt", kEveryField);
    const std::string message = problemsOf(namingFile(file.path()), R"({ "resume_from_this_restart_file": "checkpoint.cfdc" })");
    EXPECT_TRUE(contains(message, "initial_conditions.read_initial_fields_from_this_file and restart.resume_from_this_restart_file are both set")) << message;
    EXPECT_EQ(problemsOf("", R"({ "resume_from_this_restart_file": "checkpoint.cfdc" })"), "") << "the restart file alone is fine";
    EXPECT_EQ(problemsOf(namingFile(file.path()), ""), "") << "and so is the initial fields file alone";
}

/// The range of a number is the run's: 1e39 is a pressure in double precision and not in single.
TEST(InitialFieldsFileConfigTest, TheFileIsCheckedAgainstThePrecisionOfTheRun) {
    std::string text = "pressure 1e39 ";
    for (size_t i = 1; i < kCentred; ++i) text += "0 ";
    const InitialFieldsTestFile file("cfd_initial_fields_config_large.txt", text);
    EXPECT_EQ(problemsOf(namingFile(file.path()), "", "double"), "");
    const std::string message = problemsOf(namingFile(file.path()), "", "single");
    EXPECT_TRUE(contains(message, "\"1e39\" is too large for single precision")) << message;
}

/// Reading the settings back is how checking a file shows them, so the path has to come back as it went in.
TEST(InitialFieldsFileConfigTest, ThePathReadsBackAsItWasGiven) {
    const InitialFieldsTestFile file("cfd_initial_fields_config_readback.txt", kEveryField);
    const config_schema::LoadedConfig loaded = config_schema::loadConfig(configWith(namingFile(file.path()), "", "double"), "the test");
    const config_schema::Setting* setting = config_schema::findSetting("initial_conditions", "read_initial_fields_from_this_file");
    ASSERT_NE(setting, nullptr);
    EXPECT_EQ(setting->valueOf(loaded.config), nlohmann::json(file.path()));
    EXPECT_TRUE(loaded.settingsGivenByFile.count("initial_conditions.read_initial_fields_from_this_file"));
    EXPECT_TRUE(contains(config_schema::renderResolvedSettings(loaded), "read_initial_fields_from_this_file = \"" + file.path() + "\"\n"));
}
