/**
 * @file SimulationConfigSchemaTest.cpp
 * @brief GoogleTest suite for the table of settings (SimulationConfigSchema) that is the JSON file's whole documentation,
 * and for the command-line requests that print it.
 *
 * The person who runs the solver edits the JSON file and nothing else, so what the file's documentation
 * says must be true of the program. These tests check that every setting is documented; that the defaults
 * the documentation shows are the defaults the program has; that each setting changes its own member of
 * SimulationConfig and no other; that the generated example file loads and shows every setting; that the
 * loader refuses what it cannot use, and says so in terms of the file; that the cross-setting rules
 * name the settings they are about; and that each command-line request prints what the table says.
 */
#include <gtest/gtest.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "config/ConfigCommands.h"
#include "FileActions.h"
#include "MarkdownTables.h"
#include "config/SimulationConfigSchema.h"
#include "common/TextChecks.h"
#include "common/TemporaryFile.h"
#include "common/ThrownErrors.h"
#include "config/ShippedDocuments.h"
#include "CommandResult.h"
#include "common/ProjectFiles.h"

using config_schema::Setting;
using config_schema::ValueKind;
using nlohmann::json;

namespace {

using cfd_commands::CommandResult;
using cfd_commands::runFile;
using shipped_documents::bothMachines;
using shipped_documents::shippedExampleFilePath;
using shipped_documents::solverDocumentPath;
using shipped_documents::wholeFile;
using test_errors::runtimeErrorOf;
using test_files::TemporaryFile;
using test_project::projectFilePath;
using test_text::contains;
using test_text::flat;

/// @return `text` with every // removed.
std::string withoutSlashMarks(std::string text) {
    for (size_t at = text.find("//"); at != std::string::npos; at = text.find("//", at)) text.erase(at, 2);
    return text;
}

/**
 * @param text Documentation text as printed: wrapped to a width, indented, and perhaps after the // of a comment.
 * @return `text` with every // removed and each run of white space replaced by one space, so that the printed form of a
 * sentence compares equal to the sentence however it was wrapped.
 */
std::string flattened(const std::string& text) { return flat(withoutSlashMarks(text)); }
/// @return Whether `printed` holds `sentence`, ignoring how either is wrapped.
bool printsSentence(const std::string& printed, const std::string& sentence) { return contains(flattened(printed), flattened(sentence)); }

/// @return The comment block at the top of an example file, which is what a reader meets before the first setting.
std::string headerOf(const std::string& example) { return example.substr(0, example.find("\n{")); }

/// @return How many of the six fields the program's default places on a GPU other than GPU 0.
int fieldsTheDefaultPlacesBeyondTheFirstGpu() {
    const SimulationConfig defaults;
    int count = 0;
    for (const FieldGpuConfig* field : {&defaults.gpuTemperature, &defaults.gpuVelocity.x, &defaults.gpuVelocity.y, &defaults.gpuVelocity.z, &defaults.gpuPressure, &defaults.gpuPotential})
        count += field->device != 0 ? 1 : 0;
    return count;
}

/// @return A document that gives every setting the value that the example file for `machine` shows, built from the table.
json fullDocumentFor(config_schema::ExampleFor machine) {
    json root = json::object();
    for (const Setting& setting : config_schema::allSettings()) {
        json* node = &root;
        std::stringstream path(setting.section);
        std::string part;
        while (std::getline(path, part, '.')) node = &(*node)[part];
        (*node)[setting.name] = setting.exampleValueFor(machine);
    }
    return root;
}

/// @return The document for a computer with one GPU, which every computer can run; the tests that are not about the GPUs start from it.
json fullDocument() { return fullDocumentFor(config_schema::ExampleFor::OneGpu); }

/// The settings of lyapunov_exponents, each with a value that makes a measurement short.
const std::vector<std::pair<std::string, json>> kShortMeasurement = {{"number_of_exponents_to_find", 2},
                                                                      {"number_of_intervals", 3},
                                                                      {"time_steps_per_interval", 4},
                                                                      {"perturbation_length", 1e-6},
                                                                      {"warm_up_time_steps_before_measuring", 0}};

/// @return The full document with a restart file named and the averages switched on, so that no switch of the restart or output sections is refused for lack of what it needs.
json documentWithWhatTheSwitchesNeed() {
    json document = fullDocument();
    document["restart"]["resume_from_this_restart_file"] = "some_restart_file.cfdc";
    document["time_averaging"]["accumulate_time_averages_and_fourier_modes"] = true;
    return document;
}

/// @return The configuration that `document` gives.
SimulationConfig load(const json& document) { return config_schema::loadConfig(document.dump(), "the test").config; }

/// @return What loading `document` says is wrong with it, or an empty string if it loads.
std::string problemsOf(const json& document) {
    return runtimeErrorOf([&] { load(document); });
}

/// @return `document` with the setting called `name` in the dotted `section` set to `value`.
json with(json document, const std::string& section, const std::string& name, const json& value) {
    json* node = &document;
    std::stringstream path(section);
    std::string part;
    while (std::getline(path, part, '.')) node = &(*node)[part];
    (*node)[name] = value;
    return document;
}

/// @return `document` without the setting called `name` in the dotted `section`.
json without(json document, const std::string& section, const std::string& name) {
    json* node = &document;
    std::stringstream path(section);
    std::string part;
    while (std::getline(path, part, '.')) node = &(*node)[part];
    node->erase(name);
    return document;
}

/// @return A value for the setting that is legal and differs from `current`. A list's numbers lie between 0 and 1, which is inside the cavity of every document here, because the lists of extra history probe positions must.
json alternativeValue(const Setting& setting, const json& current) {
    switch (setting.kind) {
        case ValueKind::WholeNumber: {
            const int base = current.is_null() ? 3 : current.get<int>();
            for (int candidate : {base + 1, base - 1, base + 7, base * 2, 2, 5})
                if (candidate != base && setting.range.contains(candidate)) return json(candidate);
            break;
        }
        case ValueKind::NumberOrRange:
        case ValueKind::RealNumber: {
            const double base = current.is_null() ? 0.0 : current.get<double>();
            for (double candidate : {base + 0.25, base - 0.25, base * 2.0 + 0.5, 0.375, 3.5})
                if (candidate != base && setting.range.contains(candidate)) return json(candidate);
            break;
        }
        case ValueKind::Switch: return json(current.is_null() ? true : !current.get<bool>());
        case ValueKind::Text: return json(current.is_null() ? std::string("alternative") : current.get<std::string>() + "_alternative");
        case ValueKind::RealNumberList: return current == json::array({0.25, 0.75}) ? json::array({0.5}) : json::array({0.25, 0.75});
        case ValueKind::WholeNumberList: return current == json::array({0, 1}) ? json::array({0}) : json::array({0, 1});
        case ValueKind::StartingValue: return json(current.is_number() ? current.get<double>() + 0.25 : 0.25);
        case ValueKind::Choice:
            for (const config_schema::ChoiceOption& option : setting.choices)
                if (json(option.name) != current) return json(option.name);
            break;
    }
    ADD_FAILURE() << setting.path() << " has no alternative value to try";
    return current;
}

/// @return What `cfdSolver` prints and returns when started with `arguments` (the program's own name is added).
CommandResult runCommand(std::vector<std::string> arguments) {
    arguments.insert(arguments.begin(), "cfdSolver");
    std::vector<char*> argv;
    for (std::string& argument : arguments) argv.push_back(argument.data());
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    CommandResult result;
    result.status = config_schema::runConfigCommand((int)argv.size(), argv.data());
    result.out = testing::internal::GetCapturedStdout();
    result.err = testing::internal::GetCapturedStderr();
    return result;
}

/**
 * @param what What the file is to say to do: "run", "check" or "measure_speed".
 * @param exampleText The text of an example file, which says "run".
 * @return The text with the value of program.what_to_do_with_this_file changed to `what`.
 */
std::string sayingTo(const std::string& what, std::string exampleText) {
    const std::string run = "\"what_to_do_with_this_file\": \"run\"";
    const size_t at = exampleText.find(run);
    EXPECT_NE(at, std::string::npos) << "the example file does not give program.what_to_do_with_this_file as \"run\"";
    if (at != std::string::npos) exampleText.replace(at, run.size(), "\"what_to_do_with_this_file\": \"" + what + "\"");
    return exampleText;
}

/// @return `document` with every setting of lyapunov_exponents given a value that makes a short measurement, which is what asks the program to measure the exponents.
json askingForAShortMeasurement(json document) {
    for (const auto& [name, value] : kShortMeasurement) document = with(document, "lyapunov_exponents", name, value);
    return document;
}

/// @return `document` with program.what_to_do_with_this_file given as "measure_lyapunov_exponents", which earlier versions measured for, and, if `withTheSettings`, the settings of a short measurement.
json askingTheEarlierWayToMeasure(json document, bool withTheSettings) {
    document = with(document, "program", "what_to_do_with_this_file", "measure_lyapunov_exponents");
    return withTheSettings ? askingForAShortMeasurement(document) : document;
}

/// @return The four values that program.what_to_do_with_this_file can have.
std::vector<const char*> everythingAFileCanBeToldToDo() { return {"run", "check", "measure_speed", "find_largest_grid"}; }

/// @return `document` with program.what_to_do_with_this_file given as `what`.
json toldTo(const json& document, const char* what) { return with(document, "program", "what_to_do_with_this_file", what); }

/// @return `document` asking for a short measurement, whose 2 exponents have 3 paths, with lyapunov_exponents.gpu_of_each_engine given as `gpus`.
json measuringOnEnginesAt(const json& document, const json& gpus) { return with(askingForAShortMeasurement(document), "lyapunov_exponents", "gpu_of_each_engine", gpus); }

/// @return What loading the ordinary document, asking for a short measurement on engines at `gpus`, says is wrong with it, or an empty string.
std::string problemsOfEnginesAt(const json& gpus) { return problemsOf(measuringOnEnginesAt(fullDocument(), gpus)); }

} // namespace

// ------------------------------------------------------------------------------------------------------------------
// The table itself
// ------------------------------------------------------------------------------------------------------------------

/// A summary, when a setting has one, is a sentence; a setting whose name and Fortran line say it all has none.
TEST(ConfigSchemaTest, EverySettingBelongsToADocumentedSectionAndAnySummaryIsASentence) {
    for (const Setting& setting : config_schema::allSettings()) {
        SCOPED_TRACE(setting.path());
        if (!setting.summary.empty()) {
            EXPECT_EQ(setting.summary.back(), '.') << "a summary is a sentence: " << setting.summary;
        }
        EXPECT_FALSE(setting.exampleValue.is_discarded());
        const config_schema::SectionInfo* section = config_schema::findSection(setting.section);
        ASSERT_NE(section, nullptr) << "the section of the setting must be documented";
        EXPECT_FALSE(section->title.empty());
    }
}

/// Silence is for what the original's variable already explains: a setting with nothing like it in the original says what it does somewhere.
TEST(ConfigSchemaTest, ASettingThatTheOriginalHasNothingLikeIsExplainedBeyondItsName) {
    for (const Setting& setting : config_schema::allSettings()) {
        if (setting.fortranOrigin.compare(0, 4, "None") != 0) continue;
        SCOPED_TRACE(setting.path());
        const config_schema::SectionInfo* section = config_schema::findSection(setting.section);
        ASSERT_NE(section, nullptr);
        bool optionExplained = false;
        for (const config_schema::ChoiceOption& option : setting.choices) optionExplained = optionExplained || !option.meaning.empty();
        EXPECT_TRUE(!setting.summary.empty() || !setting.details.empty() || optionExplained || !section->description.empty())
            << "a setting that replaces nothing in the original has a summary, details, choices that say what they do, or a section that explains it";
    }
}

TEST(ConfigSchemaTest, EverySettingSaysWhichFortranVariableItReplacesOrThatItIsNew) {
    for (const Setting& setting : config_schema::allSettings()) {
        SCOPED_TRACE(setting.path());
        EXPECT_FALSE(setting.fortranOrigin.empty()) << "a setting that replaces a Fortran variable names it; a new one says \"None\"";
    }
}

/// The options of a choice either all say what choosing them does or, when their names say it, none does.
TEST(ConfigSchemaTest, TheOptionsOfAChoiceAllSayWhatChoosingThemDoesOrNoneDoes) {
    for (const Setting& setting : config_schema::allSettings()) {
        if (setting.kind != ValueKind::Choice) continue;
        SCOPED_TRACE(setting.path());
        EXPECT_GE(setting.choices.size(), 2u);
        size_t withMeaning = 0;
        for (const config_schema::ChoiceOption& option : setting.choices) {
            EXPECT_FALSE(option.name.empty());
            if (!option.meaning.empty()) ++withMeaning;
            EXPECT_TRUE(option.meaning.empty() || option.meaning.size() > 10u) << option.name;
        }
        EXPECT_TRUE(withMeaning == 0 || withMeaning == setting.choices.size());
    }
}

TEST(ConfigSchemaTest, SettingsHaveLongLowerCaseNamesAndNoTwoShareAName) {
    std::set<std::string> seen;
    for (const Setting& setting : config_schema::allSettings()) {
        SCOPED_TRACE(setting.path());
        const bool oneAxisOrWall = setting.name.size() <= 2 && std::string("xyz").find(setting.name[0]) != std::string::npos;
        EXPECT_TRUE(oneAxisOrWall || setting.name.size() >= 4) << "names are long enough to be understood without the manual, except x, y, z and the walls x1 to z2";
        EXPECT_TRUE(std::all_of(setting.name.begin(), setting.name.end(), [](char c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_'; }))
            << "names are lower case words joined by underscores";
        EXPECT_TRUE(setting.name[0] >= 'a' && setting.name[0] <= 'z');
        EXPECT_TRUE(seen.insert(setting.path()).second) << "two settings share this path";
    }
}

TEST(ConfigSchemaTest, EverySettingAndEverySectionCanBeFoundByItsName) {
    for (const Setting& setting : config_schema::allSettings()) {
        EXPECT_EQ(config_schema::findSetting(setting.section, setting.name), &setting) << setting.path();
        EXPECT_NE(config_schema::findSection(setting.section), nullptr) << setting.path();
    }
    for (const config_schema::SectionInfo& section : config_schema::allSections()) EXPECT_EQ(config_schema::findSection(section.path), &section) << section.path;
    EXPECT_EQ(config_schema::findSetting("grid_length", "no_such_setting"), nullptr);
    EXPECT_EQ(config_schema::findSetting("no_such_section", "grid_size"), nullptr);
    EXPECT_EQ(config_schema::findSection("no_such_section"), nullptr);
}

TEST(ConfigSchemaTest, EverySectionHoldsSettingsOrSubsectionsAndItsParentIsListedBeforeIt) {
    std::set<std::string> listed;
    for (const config_schema::SectionInfo& section : config_schema::allSections()) {
        SCOPED_TRACE(section.path);
        const size_t dot = section.path.find_last_of('.');
        if (dot != std::string::npos) EXPECT_TRUE(listed.count(section.path.substr(0, dot))) << "a subsection follows its parent";
        listed.insert(section.path);
        bool holdsSomething = false;
        for (const Setting& setting : config_schema::allSettings()) holdsSomething = holdsSomething || setting.section == section.path;
        for (const config_schema::SectionInfo& other : config_schema::allSections())
            holdsSomething = holdsSomething || other.path.compare(0, section.path.size() + 1, section.path + ".") == 0;
        EXPECT_TRUE(holdsSomething) << "an empty section would show an empty heading";
    }
}

TEST(ConfigSchemaTest, TheDefaultsTheDocumentationShowsAreTheDefaultsOfTheConfiguration) {
    const SimulationConfig defaults;
    const std::string manual = config_schema::renderReferenceMarkdown();
    for (const Setting& setting : config_schema::allSettings()) {
        if (setting.isRequired) continue;
        const json value = setting.valueOf(defaults);
        for (config_schema::ExampleFor machine : bothMachines())
            if (setting.exampleValueFor(machine) != value)
                EXPECT_FALSE(setting.exampleReasonFor(machine).empty()) << setting.path() << " shows " << setting.exampleValueFor(machine).dump()
                                                                        << " but the program defaults to " << value.dump() << ", and the example file would not say why";
        EXPECT_TRUE(contains(config_schema::renderSettingHelp(setting), "Default:     " + (value.is_null() ? std::string("null (not set)") : value.dump())))
            << setting.path();
    }
    EXPECT_TRUE(contains(manual, "- Default: none, required"));
}

TEST(ConfigSchemaTest, ARequiredSettingHasNoDefaultAndSaysSoInItsHelp) {
    bool anyRequired = false;
    for (const Setting& setting : config_schema::allSettings()) {
        if (!setting.isRequired) continue;
        anyRequired = true;
        EXPECT_TRUE(contains(config_schema::renderSettingHelp(setting), "Default:     none: the file must give it")) << setting.path();
        EXPECT_FALSE(setting.mayBeNull) << setting.path() << ": a required setting that could be null would be missing in all but name";
    }
    EXPECT_TRUE(anyRequired);
}

TEST(ConfigSchemaTest, EachSettingChangesItsOwnMemberAndNoOther) {
    const SimulationConfig base = load(fullDocument());
    const std::vector<Setting>& settings = config_schema::allSettings();
    std::vector<json> before;
    for (const Setting& setting : settings) before.push_back(setting.valueOf(base));

    for (const Setting& changed : settings) {
        SCOPED_TRACE(changed.path());
        const json wanted = alternativeValue(changed, changed.valueOf(base));
        SimulationConfig copy = base;
        changed.assign(copy, wanted);
        for (size_t i = 0; i < settings.size(); ++i) {
            if (&settings[i] == &changed) EXPECT_EQ(settings[i].valueOf(copy), wanted) << "the setting must read back what was assigned";
            else EXPECT_EQ(settings[i].valueOf(copy), before[i]) << "assigning " << changed.path() << " also changed " << settings[i].path();
        }
    }
}

TEST(ConfigSchemaTest, AnOptionalSettingGivenNullIsNotSetAndReadsBackAsNull) {
    bool anyOptional = false;
    for (const Setting& setting : config_schema::allSettings()) {
        if (!setting.mayBeNull) continue;
        anyOptional = true;
        SCOPED_TRACE(setting.path());
        SimulationConfig config = load(fullDocument());
        setting.assign(config, alternativeValue(setting, json(nullptr)));
        EXPECT_FALSE(setting.valueOf(config).is_null());
        setting.assign(config, json(nullptr));
        EXPECT_TRUE(setting.valueOf(config).is_null());
    }
    EXPECT_TRUE(anyOptional);
}

/// @return The text of a grid line file that spaces the nodes of `config`'s grid evenly.
std::string evenGridLines(const SimulationConfig& config) {
    std::ostringstream lines;
    for (size_t axis = 0; axis < 3; ++axis) {
        const double length = axis == 0 ? config.aspectRatio : axis == 1 ? config.widthRatio : 1.0;
        lines << "xyz"[axis];
        for (int i = 0; i <= config.gridIntervals[axis] + 1; ++i) lines << ' ' << length * i / (config.gridIntervals[axis] + 1);
        lines << '\n';
    }
    return lines.str();
}

namespace {

/// @return The document in which to give `setting`: the settings of the lyapunov_exponents section are accepted only together, so a document that gives one of them gives all of them.
json documentToGive(const Setting& setting) {
    const json document = documentWithWhatTheSwitchesNeed();
    return setting.section == "lyapunov_exponents" ? askingForAShortMeasurement(document) : document;
}

} // namespace

/**
 * Each setting is given a value that is not its default, and the configuration that the loader makes must hold it. A setting that
 * names a file which the loader reads to check it, as the grid line file is, is given a file that is right for the grid.
 */
TEST(ConfigSchemaTest, EverySettingGivenInTheFileReachesTheConfigurationThroughTheLoader) {
    for (const Setting& setting : config_schema::allSettings()) {
        SCOPED_TRACE(setting.path());
        const json document = documentToGive(setting);
        const SimulationConfig base = load(document);
        const TemporaryFile gridLines("cfd_schema_lines_for_the_loader_test.txt", evenGridLines(base));
        const json wanted = setting.path() == "mesh.read_grid_line_positions_from_this_file" ? json(gridLines.path()) : alternativeValue(setting, setting.valueOf(base));
        const config_schema::LoadedConfig loaded = config_schema::loadConfig(with(document, setting.section, setting.name, wanted).dump(), "the test");
        EXPECT_EQ(setting.valueOf(loaded.config), wanted);
        EXPECT_TRUE(loaded.settingsGivenByFile.count(setting.path()));
    }
}

TEST(ConfigSchemaTest, ChoicesAreCaseInsensitive) {
    for (const Setting& setting : config_schema::allSettings()) {
        if (setting.kind != ValueKind::Choice) continue;
        for (const config_schema::ChoiceOption& option : setting.choices) {
            SCOPED_TRACE(setting.path() + " = " + option.name);
            std::string upper = option.name;
            std::transform(upper.begin(), upper.end(), upper.begin(), [](unsigned char c) { return (char)std::toupper(c); });
            for (const std::string& spelling : {option.name, upper}) {
                const config_schema::LoadedConfig loaded =
                    config_schema::loadConfig(with(documentWithWhatTheSwitchesNeed(), setting.section, setting.name, spelling).dump(), "the test");
                EXPECT_EQ(setting.valueOf(loaded.config), json(option.name)) << "spelled \"" << spelling << "\"";
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------
// The documents made from the table
// ------------------------------------------------------------------------------------------------------------------

namespace {

/// @return The name of an example file as a person reads it in a failure message: the file that holds it.
std::string nameOf(config_schema::ExampleFor machine) { return config_schema::exampleFileName(machine); }

/// Checks that the example file for `machine` loads, gives every setting the value that the table shows for that computer, and explains every setting and section.
void expectTheExampleLoadsAndExplainsEverySetting(config_schema::ExampleFor machine) {
    const std::string example = config_schema::renderExampleConfig(machine);
    const config_schema::LoadedConfig loaded = config_schema::loadConfig(example, "the example");
    for (const Setting& setting : config_schema::allSettings()) {
        SCOPED_TRACE(nameOf(machine) + ": " + setting.path());
        const json shown = setting.exampleValueFor(machine);
        EXPECT_TRUE(loaded.settingsGivenByFile.count(setting.path())) << "the example leaves this setting out";
        EXPECT_EQ(setting.valueOf(loaded.config), shown);
        EXPECT_TRUE(contains(example, "\"" + setting.name + "\": " + shown.dump())) << "the example shows the value on one line";
        EXPECT_TRUE(printsSentence(example, setting.summary)) << "the example explains the setting above it";
        if (!setting.fortranOrigin.empty()) EXPECT_TRUE(printsSentence(example, "Fortran: " + setting.fortranOrigin));
        for (const config_schema::ChoiceOption& option : setting.choices) EXPECT_TRUE(printsSentence(example, option.meaning)) << option.name;
    }
    for (const config_schema::SectionInfo& section : config_schema::allSections()) {
        EXPECT_TRUE(printsSentence(example, section.title)) << nameOf(machine) << ": " << section.path;
        EXPECT_TRUE(printsSentence(example, section.description)) << nameOf(machine) << ": " << section.path;
    }
}

/// Checks that the example file for `machine` says what each bounded or chosen setting allows, and only for those.
void expectTheExampleStatesWhatEachSettingAllows(config_schema::ExampleFor machine) {
    SCOPED_TRACE(nameOf(machine));
    const std::string example = config_schema::renderExampleConfig(machine);
    EXPECT_TRUE(printsSentence(example, "Allowed: whole number, at least 2.")) << "the grid intervals";
    EXPECT_TRUE(printsSentence(example, "Allowed: number, greater than 0.")) << "the Grashof number";
    EXPECT_TRUE(printsSentence(example, "Allowed: one of \"dirichlet\", \"neumann\".")) << "the boundary conditions";
    EXPECT_TRUE(printsSentence(example, "Allowed: one of \"detect_from_the_file_itself\", \"this_programs_checkpoint\", \"original_fortran_conv_ddd\"."))
        << "the restart file format";
    size_t allowedLines = 0;
    for (size_t at = example.find("Allowed: "); at != std::string::npos; at = example.find("Allowed: ", at + 1)) ++allowedLines;
    size_t expected = 0;
    for (const Setting& setting : config_schema::allSettings()) expected += (!setting.range.describe().empty() || setting.kind == ValueKind::Choice) ? 1 : 0;
    EXPECT_EQ(allowedLines, expected) << "every setting with a range or a list of choices says what it allows, and no other does";
}

/// @return `example` without the lines that are only comments, so that what is left is the JSON that the comments sit among.
std::string withoutCommentLines(const std::string& example) {
    std::string stripped;
    std::istringstream lines(example);
    std::string line;
    while (std::getline(lines, line)) {
        const size_t first = line.find_first_not_of(' ');
        if (first != std::string::npos && line.compare(first, 2, "//") == 0) continue;
        stripped += line + "\n";
    }
    return stripped;
}

} // namespace

TEST(ConfigSchemaTest, TheGeneratedExampleFilesLoadGiveEverySettingAndShowTheDocumentedValues) {
    for (config_schema::ExampleFor machine : bothMachines()) expectTheExampleLoadsAndExplainsEverySetting(machine);
}

TEST(ConfigSchemaTest, TheExampleFilesStateWhatEachBoundedOrChosenSettingAllows) {
    for (config_schema::ExampleFor machine : bothMachines()) expectTheExampleStatesWhatEachSettingAllows(machine);
}

TEST(ConfigSchemaTest, TheExampleFilesCanBeStrippedOfTheirCommentsAndStillLoadTheSame) {
    for (config_schema::ExampleFor machine : bothMachines())
        EXPECT_EQ(json::parse(withoutCommentLines(config_schema::renderExampleConfig(machine))), fullDocumentFor(machine))
            << nameOf(machine) << ": what the comments sit among is the same document as the one built from the table";
}

/// A file is named for the computer it suits.
TEST(ConfigSchemaTest, TheTwoExampleFilesAreNamedForTheComputerTheySuit) {
    EXPECT_EQ(config_schema::exampleFileName(config_schema::ExampleFor::OneGpu), "default_config_one_gpu_machine.json");
    EXPECT_EQ(config_schema::exampleFileName(config_schema::ExampleFor::TwoGpus), "default_config_two_gpu_machine.json");
}

/// A person who opens either file sees at once which computer it is for, and is pointed to the other one.
TEST(ConfigSchemaTest, EachExampleFileStatesInItsTitleWhichComputerItIsForAndPointsToTheOther) {
    const std::string one = config_schema::renderExampleConfig(config_schema::ExampleFor::OneGpu);
    const std::string two = config_schema::renderExampleConfig(config_schema::ExampleFor::TwoGpus);
    EXPECT_TRUE(contains(one, "CONFIGURATION FOR A COMPUTER WITH ONE GPU"));
    EXPECT_FALSE(contains(one, "COMPUTER WITH TWO GPUS"));
    EXPECT_TRUE(contains(two, "CONFIGURATION FOR A COMPUTER WITH TWO GPUS"));
    EXPECT_FALSE(contains(two, "COMPUTER WITH ONE GPU"));
    EXPECT_TRUE(printsSentence(headerOf(one), "default_config_two_gpu_machine.json")) << "the one-GPU file names the two-GPU file";
    EXPECT_TRUE(printsSentence(headerOf(two), "default_config_one_gpu_machine.json")) << "the two-GPU file names the one-GPU file";
    EXPECT_FALSE(contains(headerOf(one), "default_config_one_gpu_machine.json")) << "a file does not send its reader to itself";
    EXPECT_FALSE(contains(headerOf(two), "default_config_two_gpu_machine.json"));
}

/// The two files are one default configuration: they differ in the GPU of each field that the default places beyond GPU 0, and in nothing else.
TEST(ConfigSchemaTest, TheTwoExampleFilesDifferOnlyInTheGpuOfTheFieldsTheDefaultPlacesBeyondTheFirstGpu) {
    const json one = fullDocumentFor(config_schema::ExampleFor::OneGpu);
    const json two = fullDocumentFor(config_schema::ExampleFor::TwoGpus);
    int differing = 0;
    for (const Setting& setting : config_schema::allSettings()) {
        const bool differs = setting.exampleValueFor(config_schema::ExampleFor::OneGpu) != setting.exampleValueFor(config_schema::ExampleFor::TwoGpus);
        differing += differs ? 1 : 0;
        if (differs) EXPECT_EQ(setting.name, "gpu_index_that_holds_and_solves_this_field") << setting.path();
    }
    EXPECT_EQ(differing, fieldsTheDefaultPlacesBeyondTheFirstGpu()) << "one GPU index for each field that the one-GPU file moves to GPU 0";
    EXPECT_GT(differing, 0);
    EXPECT_NE(one, two);
}

/// The file for one GPU runs on any computer with a GPU; the file for two GPUs is the placement that measured fastest, which is the program's default.
TEST(ConfigSchemaTest, TheFileForOneGpuPutsEveryFieldOnTheFirstGpuAndTheFileForTwoIsTheMeasuredFastestPlacement) {
    const SimulationConfig one = config_schema::loadConfig(config_schema::renderExampleConfig(config_schema::ExampleFor::OneGpu), "the one-GPU file").config;
    const SimulationConfig two = config_schema::loadConfig(config_schema::renderExampleConfig(config_schema::ExampleFor::TwoGpus), "the two-GPU file").config;
    EXPECT_EQ(one.fieldDevices(), std::set<int>({0}));
    EXPECT_EQ(two.fieldDevices(), std::set<int>({0, 1}));
    const SimulationConfig defaults;
    EXPECT_EQ(two.gpuTemperature.device, defaults.gpuTemperature.device);
    EXPECT_EQ(two.gpuVelocity.x.device, defaults.gpuVelocity.x.device);
    EXPECT_EQ(two.gpuVelocity.y.device, defaults.gpuVelocity.y.device);
    EXPECT_EQ(two.gpuVelocity.z.device, defaults.gpuVelocity.z.device);
    EXPECT_EQ(two.gpuPressure.device, defaults.gpuPressure.device);
    EXPECT_EQ(two.gpuPotential.device, defaults.gpuPotential.device);
}

/// Solving each field the way the default does is not a question of how many GPUs there are: both files keep the default method for every field.
TEST(ConfigSchemaTest, BothExampleFilesSolveEveryFieldTheWayTheProgramDefaultsTo) {
    const SimulationConfig defaults;
    for (config_schema::ExampleFor machine : bothMachines()) {
        const SimulationConfig loaded = config_schema::loadConfig(config_schema::renderExampleConfig(machine), nameOf(machine)).config;
        SCOPED_TRACE(nameOf(machine));
        EXPECT_EQ(loaded.gpuTemperature.useThomasAlgorithm, defaults.gpuTemperature.useThomasAlgorithm);
        EXPECT_EQ(loaded.gpuVelocity.x.useThomasAlgorithm, defaults.gpuVelocity.x.useThomasAlgorithm);
        EXPECT_EQ(loaded.gpuVelocity.y.useThomasAlgorithm, defaults.gpuVelocity.y.useThomasAlgorithm);
        EXPECT_EQ(loaded.gpuVelocity.z.useThomasAlgorithm, defaults.gpuVelocity.z.useThomasAlgorithm);
        EXPECT_EQ(loaded.gpuPressure.useThomasAlgorithm, defaults.gpuPressure.useThomasAlgorithm);
        EXPECT_EQ(loaded.gpuPotential.useThomasAlgorithm, defaults.gpuPotential.useThomasAlgorithm);
    }
}

TEST(ConfigSchemaTest, TheManualTheListAndTheHelpMentionEverySettingAndWhatItReplaces) {
    const std::string manual = config_schema::renderReferenceMarkdown();
    const std::string list = config_schema::renderSettingList();
    for (const Setting& setting : config_schema::allSettings()) {
        SCOPED_TRACE(setting.path());
        const std::string help = config_schema::renderSettingHelp(setting);
        EXPECT_TRUE(contains(manual, "\n#### `" + setting.path() + "`\n"));
        EXPECT_TRUE(contains(list, "  " + setting.name));
        EXPECT_TRUE(printsSentence(list, setting.summary));
        EXPECT_TRUE(contains(help, setting.path() + "\n"));
        for (const std::string& printed : {help, manual}) {
            EXPECT_TRUE(printsSentence(printed, setting.summary));
            EXPECT_TRUE(printsSentence(printed, setting.details)) << "the whole story is printed, not a part";
            if (!setting.fortranOrigin.empty()) EXPECT_TRUE(printsSentence(printed, "Fortran: " + setting.fortranOrigin));
            if (!setting.cost.empty()) EXPECT_TRUE(printsSentence(printed, "Cost: " + setting.cost));
            for (const config_schema::ChoiceOption& option : setting.choices) EXPECT_TRUE(printsSentence(printed, option.meaning)) << option.name;
        }
        EXPECT_FALSE(contains(list, "(required)")) << "the list names the settings and says nothing of defaults";
    }
    for (const config_schema::SectionInfo& section : config_schema::allSections()) {
        EXPECT_TRUE(printsSentence(manual, section.description)) << section.path;
        EXPECT_TRUE(contains(list, "[" + section.path + "]  " + section.title)) << section.path;
        bool holdsSettings = false;
        for (const Setting& setting : config_schema::allSettings()) holdsSettings = holdsSettings || setting.section == section.path;
        if (!holdsSettings) EXPECT_TRUE(printsSentence(list, section.description)) << "a section that holds only subsections is explained in the list too: " << section.path;
        EXPECT_TRUE(contains(manual, "- [" + section.title + "](#section-" + section.path + ") (`" + section.path + "`)\n")) << "the contents list of the manual: " << section.path;
        EXPECT_TRUE(contains(manual, "<a id=\"section-" + section.path + "\"></a>\n### " + section.title + " (`" + section.path + "`)\n")) << "the heading of the manual: " << section.path;
    }
}

/// The walls are chosen by words that say what they do, so a wall's documentation is its place, its type, its default and the Fortran line.
TEST(ConfigSchemaTest, AWallSettingIsExplainedByItsChoicesAndItsFortranLineAlone) {
    const config_schema::Setting* wall = config_schema::findSetting("temperature_boundary", "x1");
    ASSERT_NE(wall, nullptr);
    EXPECT_EQ(wall->summary, "The wall at the smallest x.");
    EXPECT_EQ(wall->details, "");
    EXPECT_TRUE(contains(wall->fortranOrigin, "EVD_BCx")) << wall->fortranOrigin;
    EXPECT_TRUE(contains(wall->fortranOrigin, "0 is dirichlet, 1 is neumann")) << "the Fortran line says how the original wrote the two kinds";
    const std::string help = config_schema::renderSettingHelp(*wall);
    EXPECT_TRUE(contains(help, "Type:        one of \"dirichlet\", \"neumann\""));
    EXPECT_TRUE(contains(help, "Fortran: EVD_BCx")) << help;
    EXPECT_FALSE(contains(help, "\"dirichlet\":")) << "no line explains a choice whose name says it";
    const std::string manual = config_schema::renderReferenceMarkdown();
    EXPECT_TRUE(contains(manual, "\n#### `temperature_boundary.x1`\n\n**The wall at the smallest x.**\n\n- Type: one of \"dirichlet\", \"neumann\"\n"
                                 "- Default: none, required\n- Fortran: EVD_BCx, Conv.dat (0 is dirichlet, 1 is neumann)\n\n#### `temperature_boundary.x2`\n"));
    EXPECT_FALSE(contains(manual, "- Choices:\n  - \"dirichlet\"")) << "no line in the manual explains a choice whose name says it";
}

/// A setting that the original's variable explains has no text of its own; its entry is its facts, and no line of it is empty.
TEST(ConfigSchemaTest, ASettingWithNoTextOfItsOwnPrintsItsFactsAndNothingElse) {
    const config_schema::Setting* aspect = config_schema::findSetting("physics", "aspect_ratio");
    ASSERT_NE(aspect, nullptr);
    EXPECT_EQ(aspect->summary, "");
    EXPECT_EQ(aspect->details, "");
    const std::string help = config_schema::renderSettingHelp(*aspect);
    EXPECT_EQ(help, "physics.aspect_ratio\n    Type:        number, greater than 0\n    Default:     none: the file must give it\n    Fortran: AspRa, Conv.dat\n");
    const std::string manual = config_schema::renderReferenceMarkdown();
    EXPECT_TRUE(contains(manual, "\n#### `physics.aspect_ratio`\n\n- Type: number, greater than 0\n- Default: none, required\n- Fortran: AspRa, Conv.dat\n"));
    EXPECT_FALSE(contains(manual, "****")) << "an empty summary is not printed in bold";
    const std::string example = config_schema::renderExampleConfig(config_schema::ExampleFor::OneGpu);
    EXPECT_TRUE(contains(example, "\n    // Fortran: AspRa, Conv.dat\n    // Allowed: number, greater than 0.\n    \"aspect_ratio\": 1.0"))
        << "the comment above the setting is its Fortran line and what it allows";
}

TEST(ConfigSchemaTest, TheHelpStatesTheTypeAndRangeOfEachSettingInWords) {
    const config_schema::Setting* intervals = config_schema::findSetting("grid_length", "x");
    ASSERT_NE(intervals, nullptr);
    EXPECT_TRUE(contains(config_schema::renderSettingHelp(*intervals), "Type:        whole number, at least 2"));
    const config_schema::Setting* boundary = config_schema::findSetting("temperature_boundary", "x1");
    ASSERT_NE(boundary, nullptr);
    EXPECT_TRUE(contains(config_schema::renderSettingHelp(*boundary), "Type:        one of \"dirichlet\", \"neumann\""));
    const config_schema::Setting* restart = config_schema::findSetting("restart", "resume_from_this_restart_file");
    ASSERT_NE(restart, nullptr);
    EXPECT_TRUE(contains(config_schema::renderSettingHelp(*restart), "or null for \"not set\""));
    EXPECT_TRUE(contains(config_schema::renderSettingHelp(*restart), "Default:     null (not set)"));
    const config_schema::Setting* serieAndHistory = config_schema::findSetting("output", "write_serie_dat_and_history_dat");
    ASSERT_NE(serieAndHistory, nullptr);
    EXPECT_TRUE(contains(config_schema::renderSettingHelp(*serieAndHistory), "Type:        true or false"));
}

TEST(ConfigSchemaTest, SearchFindsSettingsByTheOriginalsVariableAndProgramNames) {
    const std::string found = config_schema::renderSearch("Iprint");
    EXPECT_TRUE(contains(found, "restart.write_checkpoint_every_this_many_time_steps")) << found;
    EXPECT_TRUE(contains(found, "restart.resume_from_this_restart_file")) << found;
    EXPECT_TRUE(contains(found, "numerics.print_every_n_steps")) << found;
    EXPECT_EQ(config_schema::renderSearch("IPRINT"), found) << "the search ignores case";
    EXPECT_TRUE(contains(config_schema::renderSearch("Mesh_Intrp"), "restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs"));
}

TEST(ConfigSchemaTest, SearchAlsoReadsTheOneLineSummaries) {
    const std::string found = config_schema::renderSearch("helmholtz");
    EXPECT_TRUE(contains(found, "gpu.temperature.use_thomas_algorithm_instead_of_eigendecomposition_along_y")) << found;
    EXPECT_TRUE(contains(found, "gpu.velocity.x.use_thomas_algorithm_instead_of_eigendecomposition_along_y")) << found;
    EXPECT_FALSE(contains(found, "gpu.pressure.use_thomas")) << "the pressure's equation is a Poisson equation";
}

TEST(ConfigSchemaTest, SearchSaysSoWhenNothingMatchesAndSuggestsNearbyNames) {
    const std::string nothing = config_schema::renderSearch("qqqqzzzz");
    EXPECT_TRUE(contains(nothing, "No setting mentions \"qqqqzzzz\".")) << nothing;
    EXPECT_FALSE(contains(nothing, "Closest names"));
    EXPECT_TRUE(contains(nothing, "--list-settings"));
    const std::string typo = config_schema::renderSearch("tiem_step_size");
    EXPECT_TRUE(contains(typo, "No setting mentions \"tiem_step_size\".")) << typo;
    EXPECT_TRUE(contains(typo, "Closest names: time_step_size")) << typo;
}

TEST(ConfigSchemaTest, TheResolvedSettingsListEachValueUnderItsSectionWithoutSayingWhereItCameFrom) {
    json minimal = fullDocument();
    for (const char* section : {"initial", "mesh", "time_averaging", "diagnostics", "history_probe_position", "history_probe_extra_positions", "mesh_tanh_clustering_strength_per_axis", "mesh_sine_distortion_amplitude", "mesh_sine_distortion_number_of_waves", "restart", "output", "gpu"}) minimal.erase(section);
    const config_schema::LoadedConfig loaded = config_schema::loadConfig(minimal.dump(), "the test");
    const std::string report = config_schema::renderResolvedSettings(loaded);
    EXPECT_TRUE(contains(report, "\n[grid_length]\n  x = 100\n")) << report;
    EXPECT_TRUE(contains(report, "\n[restart]\n  resume_from_this_restart_file = null\n")) << report;
    EXPECT_TRUE(contains(report, "  write_checkpoint_every_this_many_time_steps = 1000\n")) << report;
    EXPECT_FALSE(contains(report, "(default)") || contains(report, "(from the file)")) << report;
    for (const Setting& setting : config_schema::allSettings()) {
        EXPECT_TRUE(contains(report, "\n[" + setting.section + "]\n")) << setting.section << " has no heading in the report";
        EXPECT_TRUE(contains(report, "  " + setting.name + " = ")) << setting.path() << " is missing from the report";
    }
}

TEST(ConfigSchemaTest, RangesKnowTheirLimitsAndDescribeThemInWords) {
    config_schema::Range unbounded;
    EXPECT_TRUE(unbounded.contains(-1e300));
    EXPECT_TRUE(unbounded.contains(1e300));
    EXPECT_EQ(unbounded.describe(), "");

    config_schema::Range atLeast;
    atLeast.lowest = 2.0;
    EXPECT_TRUE(atLeast.contains(2.0));
    EXPECT_FALSE(atLeast.contains(1.999));
    EXPECT_EQ(atLeast.describe(), "at least 2");

    config_schema::Range above;
    above.lowest = 0.0;
    above.lowestIsAllowed = false;
    EXPECT_FALSE(above.contains(0.0));
    EXPECT_TRUE(above.contains(1e-300));
    EXPECT_EQ(above.describe(), "greater than 0");

    config_schema::Range atMost;
    atMost.highest = 5.0;
    EXPECT_TRUE(atMost.contains(5.0));
    EXPECT_FALSE(atMost.contains(5.001));
    EXPECT_EQ(atMost.describe(), "at most 5");

    config_schema::Range below;
    below.highest = 5.0;
    below.highestIsAllowed = false;
    EXPECT_FALSE(below.contains(5.0));
    EXPECT_EQ(below.describe(), "less than 5");

    config_schema::Range between;
    between.lowest = 1.0;
    between.highest = 4.0;
    between.highestIsAllowed = false;
    EXPECT_TRUE(between.contains(1.0));
    EXPECT_FALSE(between.contains(4.0));
    EXPECT_EQ(between.describe(), "from 1 to 4 (not included)");
}

TEST(ConfigSchemaTest, WrapTextBreaksAtWordsIndentsEachLineAndKeepsParagraphsApart) {
    EXPECT_EQ(config_schema::wrapText("aaa bbb ccc", 8, "> "), "> aaa\n> bbb\n> ccc\n");
    EXPECT_EQ(config_schema::wrapText("aaa bbb ccc", 100, "> "), "> aaa bbb ccc\n");
    EXPECT_EQ(config_schema::wrapText("one\n\ntwo", 80, "  "), "  one\n\n  two\n");
    EXPECT_EQ(config_schema::wrapText("a   b\n c", 80, ""), "a b c\n") << "runs of white space are one space";
    EXPECT_EQ(config_schema::wrapText("aa bb", 5, ""), "aa bb\n") << "a line that exactly fills the width is kept whole";
    EXPECT_EQ(config_schema::wrapText("aa bb", 4, ""), "aa\nbb\n");
    EXPECT_EQ(config_schema::wrapText("aa bb", 7, "> "), "> aa bb\n") << "the indent counts towards the width, and a line that just fits stays whole";
    EXPECT_EQ(config_schema::wrapText("aa bb", 6, "> "), "> aa\n> bb\n");
    EXPECT_EQ(config_schema::wrapText("", 80, "  "), "");
    EXPECT_EQ(config_schema::wrapText("exceedinglylongword next", 10, ""), "exceedinglylongword\nnext\n") << "a word wider than the page is not broken";
}

TEST(ConfigSchemaTest, ClosestNamesSuggestsSimilarNamesAndNothingForUnrelatedOnes) {
    const std::vector<std::string> names = {"time_step_size", "total_time", "write_checkpoint_every_this_many_time_steps"};
    const std::vector<std::string> close = config_schema::closestNames("time_step_siz", names);
    ASSERT_FALSE(close.empty());
    EXPECT_EQ(close.front(), "time_step_size");
    EXPECT_TRUE(config_schema::closestNames("zzzzqqqq", names).empty());
    EXPECT_EQ(config_schema::closestNames("time", names), names) << "a word the names share finds them, in the order given";
    EXPECT_EQ(config_schema::closestNames("TIME_STEP_SIZE", names).front(), "time_step_size") << "the case is ignored";
    EXPECT_EQ(config_schema::closestNames("step_time_size", names).front(), "time_step_size") << "the same words in another order are close";
    EXPECT_EQ(config_schema::closestNames("TIMESTEPSIZE", {"time_step_size"}), (std::vector<std::string>{"time_step_size"}))
        << "the case is ignored in the spelling as well as in the words";
    EXPECT_EQ(config_schema::closestNames("time", {"a_time", "b_time", "c_time", "d_time"}).size(), 3u) << "at most three are suggested";
    EXPECT_EQ(config_schema::closestNames("time_step_size", {"time_step", "time_step_size"}), (std::vector<std::string>{"time_step_size", "time_step"}))
        << "the best match comes first, whatever the order the names were given in";
}

// ------------------------------------------------------------------------------------------------------------------
// What the loader refuses, and how it says so
// ------------------------------------------------------------------------------------------------------------------

TEST(ConfigSchemaTest, AMisspeltSettingIsRefusedWithTheNameItProbablyMeant) {
    const std::string problems = problemsOf(with(without(fullDocument(), "numerics", "time_step_size"), "numerics", "time_step_siz", 1e-4));
    EXPECT_TRUE(contains(problems, "has 1 problem")) << problems;
    EXPECT_TRUE(contains(problems, "\"numerics.time_step_siz\" is not a setting the program knows.")) << problems;
    EXPECT_TRUE(contains(problems, "Did you mean \"time_step_size\"")) << problems;
    EXPECT_TRUE(contains(problems, "`cfdSolver --explain <setting name>`")) << "the message says where to read more";
}

TEST(ConfigSchemaTest, ASettingInTheWrongSectionAndAnUnknownSectionAreExplained) {
    json document = fullDocument();
    document["numerics"]["hartmann"] = 5;
    document["phisics"] = json::object();
    document["time_step_size"] = 0.5;
    const std::string problems = problemsOf(document);
    EXPECT_TRUE(contains(problems, "has 3 problems")) << problems;
    EXPECT_TRUE(contains(problems, "A setting by that name belongs in the \"physics\" section")) << problems;
    EXPECT_TRUE(contains(problems, "\"phisics\" is not a section the program knows. Did you mean \"physics\"")) << problems;
    EXPECT_TRUE(contains(problems, "\"time_step_size\" sits at the top level of the file, where only sections belong.")) << problems;
    EXPECT_TRUE(contains(problems, "\"time_step_size\" is a setting of the \"numerics\" section.")) << problems;
    EXPECT_TRUE(contains(problems, "A note to yourself is fine if its name starts with an underscore.")) << problems;
}

TEST(ConfigSchemaTest, ValuesOfTheWrongTypeOrOutsideTheirRangeAreRefusedAndEveryProblemIsReportedTogether) {
    json document = fullDocument();
    document["grid_length"]["x"] = 1;
    document["grid_length"]["y"] = 12.5;
    document["physics"]["prandtl"] = "0.054";
    document["numerics"]["print_every_n_steps"] = true;
    document["mesh"]["read_grid_line_positions_from_this_file"] = 7;
    document["time_averaging"]["fourier_angular_frequencies"] = json::array({1.0, "two"});
    document["temperature_boundary"]["x1"] = "neuman";
    document["physics"]["grashof"] = nullptr;
    const std::string problems = problemsOf(document);
    EXPECT_TRUE(contains(problems, "has 8 problems")) << problems;
    EXPECT_TRUE(contains(problems, "grid_length.x must be at least 2, but the file gives 1.")) << problems;
    EXPECT_TRUE(contains(problems, "grid_length.y must be a whole number, but the file gives 12.5 (a number).")) << problems;
    EXPECT_TRUE(contains(problems, "physics.prandtl must be a number, but the file gives \"0.054\" (text).")) << problems;
    EXPECT_TRUE(contains(problems, "numerics.print_every_n_steps must be a whole number, but the file gives true (true or false).")) << problems;
    EXPECT_TRUE(contains(problems, "mesh.read_grid_line_positions_from_this_file must be text in quotes, but the file gives 7 (a number).")) << problems;
    EXPECT_TRUE(contains(problems, "time_averaging.fourier_angular_frequencies must hold only numbers, but entry 2 is \"two\".")) << problems;
    EXPECT_TRUE(contains(problems, "temperature_boundary.x1 = \"neuman\" is not valid; it must be one of \"dirichlet\", \"neumann\". Did you mean \"neumann\"")) << problems;
    EXPECT_TRUE(contains(problems, "physics.grashof is null, which this setting does not accept")) << problems;
}

TEST(ConfigSchemaTest, AChoiceGivenANumberOrASwitchIsRefusedAndTheMessageListsTheNamesToUse) {
    for (const json& wrong : {json(1), json(0), json(true), json(2.5), json::array({"dirichlet"}), json::object()}) {
        SCOPED_TRACE(wrong.dump());
        const std::string problems = problemsOf(with(fullDocument(), "temperature_boundary", "y1", wrong));
        EXPECT_TRUE(contains(problems, "has 1 problem:")) << problems;
        EXPECT_TRUE(contains(problems, "temperature_boundary.y1 must be one of \"dirichlet\", \"neumann\" (in quotes), but the file gives " + wrong.dump() + ".")) << problems;
    }
}

TEST(ConfigSchemaTest, AStartingValueGivenSomethingElseThanANumberOrTheNameOfAFileIsRefused) {
    const std::vector<std::pair<json, std::string>> wrong = {{json(true), "true or false"}, {json::array({1.0}), "a list"}, {json::object(), "a section"}};
    for (const auto& [value, kind] : wrong) {
        SCOPED_TRACE(value.dump());
        const std::string problems = problemsOf(with(fullDocument(), "initial.velocity", "y", value));
        EXPECT_TRUE(contains(problems, "has 1 problem:")) << problems;
        EXPECT_TRUE(contains(problems, "initial.velocity.y must be a number, the name of a text file in quotes, or uniform(low, high) or gaussian(mean, standard_deviation) in quotes, but the file gives " + value.dump() + " (" + kind + ").")) << problems;
    }
    EXPECT_TRUE(contains(problemsOf(with(fullDocument(), "initial", "pressure", json(nullptr))), "initial.pressure is null, which this setting does not accept; give it a value."));
}

TEST(ConfigSchemaTest, AStartingValueIsANumberUntilTheFileNamesAFileOrARandomStart) {
    const SimulationConfig defaults;
    EXPECT_TRUE(defaults.initialTemperature.isNumber());
    EXPECT_TRUE(defaults.initialPressure.isNumber());
    for (const Setting& setting : config_schema::allSettings()) {
        if (setting.kind != ValueKind::StartingValue) continue;
        SCOPED_TRACE(setting.path());
        EXPECT_TRUE(setting.valueOf(defaults).is_number());
        SimulationConfig config;
        setting.assign(config, json("start.txt"));
        EXPECT_EQ(setting.valueOf(config), json("start.txt"));
        setting.assign(config, json("gaussian(0, 1)"));
        EXPECT_EQ(setting.valueOf(config), json("gaussian(0, 1)"));
        setting.assign(config, json(0.5));
        EXPECT_EQ(setting.valueOf(config), json(0.5));
    }
}

TEST(ConfigSchemaTest, ASectionWrittenWhereASettingBelongsIsRefusedAsAValueOfTheWrongType) {
    json document = fullDocument();
    document["grid_length"]["x"] = json::object({{"intervals", 10}});
    document["physics"]["grashof"] = json::object();
    document["mesh"]["read_grid_line_positions_from_this_file"] = json::object({{"path", "."}});
    const std::string problems = problemsOf(document);
    EXPECT_TRUE(contains(problems, "has 3 problems")) << problems;
    EXPECT_TRUE(contains(problems, "grid_length.x must be a whole number, but the file gives {\"intervals\":10} (a section).")) << problems;
    EXPECT_TRUE(contains(problems, "physics.grashof must be a number, but the file gives {} (a section).")) << problems;
    EXPECT_TRUE(contains(problems, "mesh.read_grid_line_positions_from_this_file must be text in quotes, but the file gives {\"path\":\".\"} (a section).")) << problems;
    EXPECT_FALSE(contains(problems, "is not a section the program knows")) << "these are settings, not sections";
}

TEST(ConfigSchemaTest, ASwitchWrittenAsANumberOrAListWrittenAsOneNumberIsRefused) {
    json document = fullDocument();
    document["output"]["write_serie_dat_and_history_dat"] = 1;
    document["time_averaging"]["fourier_angular_frequencies"] = 3.0;
    document["grid_length"]["z"] = 1e20;
    const std::string problems = problemsOf(document);
    EXPECT_TRUE(contains(problems, "has 3 problems")) << problems;
    EXPECT_TRUE(contains(problems, "output.write_serie_dat_and_history_dat must be true or false (written without quotes, and not 0 or 1), but the file gives 1.")) << problems;
    EXPECT_TRUE(contains(problems, "time_averaging.fourier_angular_frequencies must be a list of numbers such as [1.5, 2.5], but the file gives 3.0 (a number).")) << problems;
    EXPECT_TRUE(contains(problems, "grid_length.z is too large to be a whole-number setting")) << problems;
}

TEST(ConfigSchemaTest, AWholeNumberWrittenWithADecimalPointIsAccepted) {
    const SimulationConfig config = load(with(fullDocument(), "grid_length", "x", 64.0));
    EXPECT_EQ(config.gridIntervals.x, 64);
}

TEST(ConfigSchemaTest, ANumberOutsideItsRangeNamesTheRangeInWords) {
    EXPECT_TRUE(contains(problemsOf(with(fullDocument(), "physics", "grashof", 0.0)), "physics.grashof must be greater than 0, but the file gives 0."));
    EXPECT_TRUE(contains(problemsOf(with(fullDocument(), "physics", "hartmann", -1.0)), "physics.hartmann must be at least 0, but the file gives -1."));
    EXPECT_EQ(problemsOf(with(fullDocument(), "physics", "hartmann", 0.0)), "") << "a Hartmann number of zero is a legal problem: no magnetic field";
}

TEST(ConfigSchemaTest, AMissingRequiredSettingIsNamedAndAWholeMissingSectionIsOneProblem) {
    json document = fullDocument();
    document.erase("physics");
    document["grid_length"].erase("z");
    const std::string problems = problemsOf(document);
    EXPECT_TRUE(contains(problems, "has 2 problems")) << problems;
    EXPECT_TRUE(contains(problems, "config is missing the required \"physics\" section, which must give: ")) << problems;
    EXPECT_TRUE(contains(problems, "grid_length.z is required but missing from the config file")) << problems;
}

TEST(ConfigSchemaTest, EveryRequiredSettingIsReportedWhenTheFileIsEmpty) {
    const std::string problems = problemsOf(json::object());
    EXPECT_TRUE(contains(problems, "config is missing the required \"grid_length\" section")) << problems;
    EXPECT_TRUE(contains(problems, "config is missing the required \"physics\" section")) << problems;
    EXPECT_TRUE(contains(problems, "config is missing the required \"numerics\" section")) << problems;
    EXPECT_TRUE(contains(problems, "config is missing the required \"temperature_boundary\" section")) << problems;
    EXPECT_TRUE(contains(problems, "config is missing the required \"electric_potential_boundary\" section")) << problems;
    for (const Setting& setting : config_schema::allSettings())
        if (setting.isRequired) EXPECT_TRUE(contains(problems, setting.name)) << setting.path();
    EXPECT_FALSE(contains(problems, "restart")) << "nothing optional is demanded";
}

/// A section may also be written as one key that holds its dots, which gives the same settings; a setting given both ways is refused.
TEST(ConfigSchemaTest, ASectionWrittenAsOneKeyWithDotsGivesTheSameSettingsAndASettingGivenBothWaysIsRefused) {
    json document = without(fullDocument(), "gpu", "velocity");
    document["gpu.velocity.y"] = json::object({{"gpu_index_that_holds_and_solves_this_field", 0}});
    document["gpu"]["velocity"]["x"] = json::object({{"gpu_index_that_holds_and_solves_this_field", 0}});
    document["gpu"]["velocity"]["z"] = json::object({{"gpu_index_that_holds_and_solves_this_field", 0}});
    EXPECT_EQ(problemsOf(document), "");
    document["gpu"]["velocity"]["y"] = json::object({{"gpu_index_that_holds_and_solves_this_field", 1}});
    const std::string problems = problemsOf(document);
    EXPECT_TRUE(contains(problems, "has 1 problem:")) << problems;
    EXPECT_TRUE(contains(problems, "gpu.velocity.y.gpu_index_that_holds_and_solves_this_field is given twice.")) << problems;
}

TEST(ConfigSchemaTest, CommentsAreAllowedAndSoAreNotesWhoseNamesBeginWithAnUnderscore) {
    std::string noted = "// a comment\n" + fullDocument().dump(2);
    noted.insert(noted.find('{') + 1, "\n \"_note_to_myself\": \"this entry is ignored\", /* and so is this comment */");
    EXPECT_NO_THROW(config_schema::loadConfig(noted, "the test"));
    json document = fullDocument();
    document["grid_length"]["_why_this_grid"] = "chosen to match the Fortran run";
    document["_notes"] = json::object({{"anything", json::array({1, 2, 3})}});
    EXPECT_EQ(problemsOf(document), "");
}

TEST(ConfigSchemaTest, MalformedJsonAndRepeatedKeysAreReportedAsProblemsOfTheFile) {
    try {
        config_schema::loadConfig("{ \"grid_length\": { ", "broken.json");
        FAIL() << "malformed JSON must be refused";
    } catch (const std::runtime_error& error) {
        EXPECT_TRUE(contains(error.what(), "Malformed JSON in broken.json")) << error.what();
    }
    try {
        config_schema::loadConfig("[1, 2, 3]", "list.json");
        FAIL() << "a file that is not an object must be refused";
    } catch (const std::runtime_error& error) {
        EXPECT_TRUE(contains(error.what(), "list.json must hold one JSON object")) << error.what();
    }
    std::string text = fullDocument().dump(2);
    const std::string marker = "\"grid_length\": {";
    text.replace(text.find(marker), marker.size(), marker + " \"x\": 50,");
    std::string problems;
    try {
        config_schema::loadConfig(text, "repeated.json");
    } catch (const std::runtime_error& error) {
        problems = error.what();
    }
    EXPECT_TRUE(contains(problems, "repeated.json has 1 problem:")) << problems;
    EXPECT_TRUE(contains(problems, "\"x\" appears twice in grid_length")) << problems;
}

TEST(ConfigSchemaTest, CrossSettingRulesNameTheSettingsTheyAreAbout) {
    json pressure = with(fullDocument(), "output", "write_pres_av_dat_pressure_average", true);
    EXPECT_TRUE(contains(problemsOf(pressure), "output.write_pres_av_dat_pressure_average is on, but time_averaging.accumulate_time_averages_and_fourier_modes is off"));
    EXPECT_EQ(problemsOf(with(pressure, "time_averaging", "accumulate_time_averages_and_fourier_modes", true)), "");

    json divide = with(fullDocument(), "physics", "divide_gravitational_scale_by_hartmann_number", true);
    divide = with(divide, "physics", "hartmann", 0.0);
    EXPECT_TRUE(contains(problemsOf(divide), "physics.divide_gravitational_scale_by_hartmann_number is on, but physics.hartmann is 0"));
    EXPECT_EQ(problemsOf(with(divide, "physics", "hartmann", 10.0)), "");

    const std::string probe = problemsOf(with(fullDocument(), "history_probe_position", "x", 5.0));
    EXPECT_TRUE(contains(probe, "history_probe_position.x is 5, outside the cavity, which spans 0 to 1 along x.")) << probe;
    EXPECT_TRUE(contains(problemsOf(with(fullDocument(), "history_probe_position", "z", 1.5)), "history_probe_position.z is 1.5, outside the cavity, which spans 0 to 1 along z."));
    EXPECT_TRUE(contains(problemsOf(with(fullDocument(), "history_probe_position", "y", -0.5)), "history_probe_position.y must be at least 0, but the file gives -0.5."))
        << "a negative position is stopped by the setting's own range, before the cavity rule";
    EXPECT_EQ(problemsOf(with(with(fullDocument(), "physics", "aspect_ratio", 6.0), "history_probe_position", "x", 5.0)), "")
        << "the cavity's length along x is the aspect ratio, so a probe at 5 is inside a cavity of 6";

    for (const char* axis : {"x", "y", "z"}) {
        const std::string name = axis;
        EXPECT_EQ(problemsOf(with(fullDocument(), "history_probe_position", name, 0.0)), "") << "a probe on the first wall is inside the cavity: " << name;
        EXPECT_EQ(problemsOf(with(fullDocument(), "history_probe_position", name, 1.0)), "") << "a probe on the last wall is inside the cavity: " << name;
        EXPECT_NE(problemsOf(with(fullDocument(), "history_probe_position", name, 1.0001)), "") << "a probe beyond the last wall is not: " << name;
    }

    json sine = with(fullDocument(), "mesh_sine_distortion_amplitude", "y", 0.2);
    EXPECT_EQ(problemsOf(sine), "") << "the amplitude only matters when the distortion is on";
    sine = with(sine, "mesh", "apply_sine_distortion_before_tanh_clustering", true);
    EXPECT_TRUE(contains(problemsOf(sine), "mesh_sine_distortion_amplitude.y is 0.2; with 1 wave(s) its magnitude must stay below 1/(2 pi * 1) = 0.159155")) << problemsOf(sine);
    EXPECT_TRUE(contains(problemsOf(with(sine, "mesh_sine_distortion_amplitude", "y", -0.2)), "mesh_sine_distortion_amplitude.y is -0.2")) << "a negative amplitude folds the mesh as well";
    EXPECT_EQ(problemsOf(with(sine, "mesh_sine_distortion_amplitude", "y", 0.15)), "") << "the original's own amplitude, 0.12, and anything below 1/(2 pi) are fine";
    EXPECT_EQ(problemsOf(with(sine, "mesh_sine_distortion_amplitude", "y", -0.15)), "");
}

TEST(ConfigSchemaTest, TheRestartSwitchesThatNeedAFileAreRefusedWithoutOne) {
    json document = with(fullDocument(), "restart", "reset_clock_to_zero_after_reading", true);
    document = with(document, "restart", "interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs", true);
    document = with(document, "restart", "restart_file_format", "original_fortran_conv_ddd");
    const std::string problems = problemsOf(document);
    EXPECT_TRUE(contains(problems, "has 3 problems")) << problems;
    EXPECT_TRUE(contains(problems, "restart.reset_clock_to_zero_after_reading is on, but restart.resume_from_this_restart_file is null")) << problems;
    EXPECT_TRUE(contains(problems, "restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs is on, but restart.resume_from_this_restart_file is null")) << problems;
    EXPECT_TRUE(contains(problems, "restart.restart_file_format names a format, but restart.resume_from_this_restart_file is null")) << problems;
    EXPECT_EQ(problemsOf(with(document, "restart", "resume_from_this_restart_file", "Conv.ddd")), "");
}

/**
 * Conv.ddd is written by default, as the original writes it, and one record of it cannot hold more than 2 GiB. On a grid whose
 * temperature array is larger the first checkpoint would fail, perhaps hours into a run, so the file is refused at the start
 * unless it turns Conv.ddd off. The largest grid that fits has 642 intervals along every axis.
 */
TEST(ConfigSchemaTest, AGridTooLargeForTheOriginalsRestartFileIsRefusedAtTheStartUnlessThatFileIsSwitchedOff) {
    const auto gridOf = [](int x, int y, int z) {
        json document = with(fullDocument(), "grid_length", "x", x);
        document = with(document, "grid_length", "y", y);
        return with(document, "grid_length", "z", z);
    };
    const std::string problems = problemsOf(gridOf(643, 643, 643));
    EXPECT_TRUE(contains(problems, "restart.also_write_the_original_fortran_conv_ddd_beside_each_checkpoint is on")) << problems;
    EXPECT_TRUE(contains(problems, "643 x 643 x 643 intervals")) << problems;
    EXPECT_TRUE(contains(problems, "2156689088 bytes")) << problems;
    EXPECT_TRUE(contains(problems, "Set it to false")) << problems;
    EXPECT_EQ(problemsOf(without(gridOf(643, 643, 643), "restart", "also_write_the_original_fortran_conv_ddd_beside_each_checkpoint")), problems)
        << "leaving the setting out is the same as turning it on, which is the default";
    EXPECT_EQ(problemsOf(with(gridOf(643, 643, 643), "restart", "also_write_the_original_fortran_conv_ddd_beside_each_checkpoint", false)), "")
        << "checkpoint.cfdc has no such limit, so the grid is fine once Conv.ddd is off";
    EXPECT_EQ(problemsOf(gridOf(642, 642, 642)), "") << "the largest grid whose temperature array fits in one record";
    EXPECT_EQ(problemsOf(gridOf(643, 643, 100)), "") << "the limit is on the size of the largest array, not on one axis";
}

TEST(ConfigSchemaTest, TheCrossSettingRulesAreNotCheckedWhileTheFileHasOtherProblemsAndAreReportedOnceItDoesNot) {
    json document = with(fullDocument(), "output", "write_pres_av_dat_pressure_average", true);
    document = with(document, "grid_length", "x", 1);
    const std::string problems = problemsOf(document);
    EXPECT_TRUE(contains(problems, "has 1 problem:")) << problems;
    EXPECT_FALSE(contains(problems, "write_pres_av_dat_pressure_average")) << "fix the first kind of problem, and the second is reported next";
}

/// A file that gives every setting of the lyapunov_exponents section measures the exponents, whatever it says to do with the file, so that "check" and "measure_speed" can say what the measurement takes.
TEST(ConfigSchemaTest, AFileThatGivesEverySettingOfTheLyapunovSectionMeasuresWhateverItIsToldToDo) {
    for (const char* what : everythingAFileCanBeToldToDo())
        EXPECT_TRUE(load(toldTo(askingForAShortMeasurement(fullDocument()), what)).measuresLyapunovExponents()) << what;
}

/// The settings of the section are null unless the file gives them, and then the program measures nothing.
TEST(ConfigSchemaTest, AFileThatGivesNoSettingOfTheLyapunovSectionMeasuresNothing) {
    for (const char* what : everythingAFileCanBeToldToDo()) {
        const SimulationConfig config = load(toldTo(fullDocument(), what));
        EXPECT_FALSE(config.lyapunov.isAsked()) << what;
        EXPECT_FALSE(config.measuresLyapunovExponents()) << what;
    }
}

/// A file that gives some of the settings and not the rest is refused, and the message names the ones it gave and the ones that are null.
TEST(ConfigSchemaTest, SomeSettingsOfTheLyapunovSectionWithoutTheRestAreRefusedAndEachOneThatIsNullIsNamed) {
    const std::string problems = problemsOf(with(fullDocument(), "lyapunov_exponents", "number_of_intervals", 3));
    EXPECT_TRUE(contains(problems, "has 1 problem:")) << problems;
    EXPECT_TRUE(contains(problems, "The file gives lyapunov_exponents.number_of_intervals of the lyapunov_exponents settings but null for ")) << problems;
    for (const auto& [name, value] : kShortMeasurement)
        if (name != "number_of_intervals") EXPECT_TRUE(contains(problems, "lyapunov_exponents." + name)) << name << " is not named in:\n" << problems;
    EXPECT_TRUE(contains(problems, "a file that gives none of them measures nothing")) << problems;
}

/// One setting that is null while the rest are given is the only one that the message names as null.
TEST(ConfigSchemaTest, OneLyapunovSettingThatIsNullIsNamedAlone) {
    const std::string problems = problemsOf(with(askingForAShortMeasurement(fullDocument()), "lyapunov_exponents", "number_of_intervals", nullptr));
    EXPECT_TRUE(contains(problems, "but null for lyapunov_exponents.number_of_intervals. A measurement")) << problems;
    EXPECT_FALSE(contains(problems.substr(problems.find("but null for ")), "number_of_exponents_to_find")) << "that one was given:\n" << problems;
}

/// The measurement keeps every field on one GPU, and a file that asks for it with the fields on two is refused whatever it says to do, so that "check" says so before the run does.
TEST(ConfigSchemaTest, MeasuringTheLyapunovExponentsNeedsEveryFieldOnOneGpuWhateverTheFileIsToldToDo) {
    for (const char* what : everythingAFileCanBeToldToDo()) {
        const std::string problems = problemsOf(toldTo(askingForAShortMeasurement(fullDocumentFor(config_schema::ExampleFor::TwoGpus)), what));
        EXPECT_TRUE(contains(problems, "so it measures the Lyapunov exponents, which needs every field on one GPU, but the gpu settings put them on GPUs")) << what << "\n" << problems;
        EXPECT_TRUE(contains(problems, "Give each gpu_index_that_holds_and_solves_this_field the same value.")) << what << "\n" << problems;
    }
}

/// A file that gives no setting of the section is not asked to measure, so that fields on two GPUs, which a run may have, are no problem.
TEST(ConfigSchemaTest, AFileThatGivesNoLyapunovSettingMayPutItsFieldsOnTwoGpusWhateverItIsToldToDo) {
    for (const char* what : everythingAFileCanBeToldToDo()) EXPECT_EQ(problemsOf(toldTo(fullDocumentFor(config_schema::ExampleFor::TwoGpus), what)), "") << what;
}

/// The values that program.what_to_do_with_this_file can have are the four, and the one that earlier versions measured for is not among them.
TEST(ConfigSchemaTest, TheValuesOfWhatToDoDoNotIncludeTheOneThatEarlierVersionsMeasuredFor) {
    const Setting* setting = config_schema::findSetting("program", "what_to_do_with_this_file");
    ASSERT_NE(setting, nullptr);
    std::vector<std::string> names;
    for (const config_schema::ChoiceOption& option : setting->choices) names.push_back(option.name);
    EXPECT_EQ(names, (std::vector<std::string>{"run", "check", "measure_speed", "find_largest_grid"}));
}

/// A file written for earlier versions, which says "measure_lyapunov_exponents" and gives the settings, loads as it measured: as a run that measures.
TEST(ConfigSchemaTest, TheEarlierValueForMeasuringIsReadAsRunAndMeasuresWhenTheSettingsAreGiven) {
    const SimulationConfig config = load(askingTheEarlierWayToMeasure(fullDocument(), true));
    EXPECT_EQ(config.whatToDo, WhatToDo::Run);
    EXPECT_TRUE(config.measuresLyapunovExponents());
    EXPECT_EQ(problemsOf(askingTheEarlierWayToMeasure(fullDocument(), true)), "");
}

/// The earlier value asked for a measurement, so a file that says it and gives no setting is refused, as it was, and each setting that it lacks is named.
TEST(ConfigSchemaTest, TheEarlierValueForMeasuringWithoutTheSettingsIsRefusedAsEarlierVersionsRefusedIt) {
    const std::string problems = problemsOf(askingTheEarlierWayToMeasure(fullDocument(), false));
    for (const auto& [name, value] : kShortMeasurement) EXPECT_TRUE(contains(problems, "lyapunov_exponents." + name)) << name << " is not named in:\n" << problems;
    EXPECT_TRUE(contains(problems, "program.what_to_do_with_this_file is \"measure_lyapunov_exponents\", which needs every setting of the lyapunov_exponents section")) << problems;
}

// ------------------------------------------------------------------------------------------------------------------
// The engines of a measurement of the Lyapunov exponents
// ------------------------------------------------------------------------------------------------------------------

/// The list of engines is an optional list of whole numbers in the lyapunov_exponents section, null unless the file gives it, and the name that the program's code refers to it by is the setting's.
TEST(ConfigSchemaTest, TheEnginesAreAnOptionalListOfWholeNumbersInTheLyapunovSection) {
    const Setting* setting = config_schema::findSetting("lyapunov_exponents", "gpu_of_each_engine");
    ASSERT_NE(setting, nullptr);
    EXPECT_EQ(setting->path(), kEngineGpusSetting);
    EXPECT_EQ(setting->kind, ValueKind::WholeNumberList);
    EXPECT_TRUE(setting->mayBeNull);
    EXPECT_FALSE(setting->isRequired);
    EXPECT_TRUE(setting->range.contains(0));
    EXPECT_FALSE(setting->range.contains(-1));
    EXPECT_FALSE(load(fullDocument()).lyapunov.gpuOfEachEngine.has_value());
    EXPECT_TRUE(setting->valueOf(load(fullDocument())).is_null());
}

/// The documentation says what the list holds and what its entries may be.
TEST(ConfigSchemaTest, TheHelpOfTheEnginesSaysItIsAListOfWholeNumbersFromZeroThatMayBeNull) {
    const Setting* setting = config_schema::findSetting("lyapunov_exponents", "gpu_of_each_engine");
    ASSERT_NE(setting, nullptr);
    EXPECT_TRUE(contains(config_schema::renderSettingHelp(*setting), "list of whole numbers, each at least 0, or null for \"not set\"")) << config_schema::renderSettingHelp(*setting);
}

/// A file that asks for a measurement and lists the GPUs of the engines loads with them in the order given, and a GPU may be listed twice, which puts two solvers on it.
TEST(ConfigSchemaTest, AFileThatListsTheGpusOfTheEnginesLoadsWithThemInTheOrderGiven) {
    for (const json& gpus : {json::array({0, 1}), json::array({1, 0}), json::array({0, 0}), json::array({2}), json::array({0, 1, 1})}) {
        SCOPED_TRACE(gpus.dump());
        const SimulationConfig config = load(measuringOnEnginesAt(fullDocument(), gpus));
        EXPECT_EQ(*config.lyapunov.gpuOfEachEngine, gpus.get<std::vector<int>>());
        EXPECT_EQ(config.lyapunov.engines(), gpus.size());
        EXPECT_TRUE(config.measuresLyapunovExponents());
    }
}

/// A whole number is a whole number whether the file writes 1 or 1.0, as for every other setting that takes one.
TEST(ConfigSchemaTest, AnEntryOfTheEnginesMayBeWrittenWithAZeroFraction) {
    EXPECT_EQ(*load(measuringOnEnginesAt(fullDocument(), json::array({0.0, 1.0}))).lyapunov.gpuOfEachEngine, (std::vector<int>{0, 1}));
}

/// Without the list a measurement has one solver, and the list does not change what asks for a measurement: only the five settings do.
TEST(ConfigSchemaTest, TheListOfEnginesIsNotWhatAsksForAMeasurement) {
    SimulationConfig config;
    EXPECT_EQ(config.lyapunov.engines(), 1u);
    config.lyapunov.gpuOfEachEngine = std::vector<int>{0, 1, 0};
    EXPECT_EQ(config.lyapunov.engines(), 3u);
    EXPECT_FALSE(config.lyapunov.isAsked());
    EXPECT_FALSE(config.lyapunov.isComplete());
    EXPECT_FALSE(config.measuresLyapunovExponents());
}

/// A list of engines in a file that does not ask for a measurement is refused, and the message names the five settings that ask for one, so that nobody believes that the file measures.
TEST(ConfigSchemaTest, AListOfEnginesWithoutTheSettingsThatAskForAMeasurementIsRefused) {
    const std::string problems = problemsOf(with(fullDocument(), "lyapunov_exponents", "gpu_of_each_engine", json::array({0, 1})));
    EXPECT_TRUE(contains(problems, "has 1 problem:")) << problems;
    EXPECT_TRUE(contains(problems, "The file gives lyapunov_exponents.gpu_of_each_engine, which only a measurement of the Lyapunov exponents uses, but null for ")) << problems;
    for (const auto& [name, value] : kShortMeasurement) EXPECT_TRUE(contains(problems, "lyapunov_exponents." + name)) << name << " is not named in:\n" << problems;
    EXPECT_TRUE(contains(problems, "Give them, or set lyapunov_exponents.gpu_of_each_engine to null.")) << problems;
}

/// The list is not one of the settings that a file gives together: a file that gives it with only some of the five is told about the five, and the list is not named as null.
TEST(ConfigSchemaTest, TheListOfEnginesIsNotCountedAmongTheSettingsThatAFileGivesTogether) {
    const json document = with(with(fullDocument(), "lyapunov_exponents", "number_of_intervals", 3), "lyapunov_exponents", "gpu_of_each_engine", json::array({0, 1}));
    const std::string problems = problemsOf(document);
    EXPECT_TRUE(contains(problems, "has 1 problem:")) << problems;
    ASSERT_TRUE(contains(problems, "but null for ")) << problems;
    EXPECT_FALSE(contains(problems.substr(problems.find("but null for ")), "gpu_of_each_engine")) << problems;
}

/// What is not a list of at least one whole number is refused, and the message says what the setting takes and what the file gave.
TEST(ConfigSchemaTest, TheListOfEnginesMustBeAListOfAtLeastOneWholeNumber) {
    for (const json& wrong : {json(2), json("0, 1"), json(true), json::array()}) {
        SCOPED_TRACE(wrong.dump());
        const std::string problems = problemsOfEnginesAt(wrong);
        EXPECT_TRUE(contains(problems, "lyapunov_exponents.gpu_of_each_engine must be a list of whole numbers such as [0, 1], with at least one, but the file gives " + wrong.dump())) << problems;
    }
}

/// An entry that is negative, has a fraction, is text or is too large for a whole number is refused, and the message numbers the entry, counting from 1.
TEST(ConfigSchemaTest, EachEntryOfTheListOfEnginesMustBeAWholeNumberFromZero) {
    const std::string name = "lyapunov_exponents.gpu_of_each_engine, entry ";
    EXPECT_TRUE(contains(problemsOfEnginesAt(json::array({0, -1})), name + "2, must be at least 0, but the file gives -1."));
    EXPECT_TRUE(contains(problemsOfEnginesAt(json::array({0.5, 1})), name + "1, must be a whole number, but the file gives 0.5 (a number)."));
    EXPECT_TRUE(contains(problemsOfEnginesAt(json::array({0, "1"})), name + "2, must be a whole number, but the file gives \"1\" (text)."));
    EXPECT_TRUE(contains(problemsOfEnginesAt(json::array({0, 1e12})), name + "2, is too large to be a whole-number setting: "));
}

/// Every entry that is wrong is named, not only the first.
TEST(ConfigSchemaTest, EveryWrongEntryOfTheListOfEnginesIsNamed) {
    const std::string problems = problemsOfEnginesAt(json::array({-1, 0, -2}));
    EXPECT_TRUE(contains(problems, "has 2 problems:")) << problems;
    EXPECT_TRUE(contains(problems, "entry 1, must be at least 0, but the file gives -1.")) << problems;
    EXPECT_TRUE(contains(problems, "entry 3, must be at least 0, but the file gives -2.")) << problems;
}

/// As many engines as paths are allowed: 2 exponents are followed along 3 paths. More are refused, because an engine without a path does nothing and holds a solver's memory.
TEST(ConfigSchemaTest, MoreEnginesThanPathsAreRefusedAndAsManyAsThePathsAreNot) {
    EXPECT_EQ(problemsOfEnginesAt(json::array({0, 1, 2})), "");
    const std::string problems = problemsOfEnginesAt(json::array({0, 1, 2, 3}));
    EXPECT_TRUE(contains(problems, "lyapunov_exponents.gpu_of_each_engine lists 4 engines, but a measurement of 2 exponents has 3 paths (the flow, and a perturbed copy of it for each exponent)")) << problems;
    EXPECT_TRUE(contains(problems, "List at most 3 engines, or ask for more exponents.")) << problems;
}

/// Fields on two GPUs are no problem for a measurement that lists its engines, because each engine puts every field on its own GPU; the same file without the list is refused and is told of the list.
TEST(ConfigSchemaTest, FieldsOnTwoGpusAreNoProblemForAMeasurementThatListsItsEngines) {
    const json twoGpus = fullDocumentFor(config_schema::ExampleFor::TwoGpus);
    for (const char* what : everythingAFileCanBeToldToDo()) {
        SCOPED_TRACE(what);
        EXPECT_EQ(problemsOf(toldTo(measuringOnEnginesAt(twoGpus, json::array({0, 1})), what)), "");
        const std::string problems = problemsOf(toldTo(askingForAShortMeasurement(twoGpus), what));
        EXPECT_TRUE(contains(problems, "Or give lyapunov_exponents.gpu_of_each_engine, which puts a complete solver on each GPU that it lists.")) << problems;
    }
}

/// An engine's configuration is the file's with every field on the engine's GPU and nothing else changed, and the file's own configuration is left as it was.
TEST(ConfigSchemaTest, WithEveryFieldOnPutsEveryFieldOnOneGpuAndChangesNothingElse) {
    const SimulationConfig original = load(fullDocumentFor(config_schema::ExampleFor::TwoGpus));
    ASSERT_GT(original.fieldDevices().size(), 1u);
    const SimulationConfig moved = original.withEveryFieldOn(3);
    EXPECT_EQ(moved.fieldDevices(), (std::set<int>{3}));
    EXPECT_GT(original.fieldDevices().size(), 1u);
    for (const Setting& setting : config_schema::allSettings()) {
        const bool placesAField = setting.name == "gpu_index_that_holds_and_solves_this_field";
        EXPECT_EQ(setting.valueOf(moved), placesAField ? json(3) : setting.valueOf(original)) << setting.path();
    }
}

// ------------------------------------------------------------------------------------------------------------------
// The GPUs of the runs that go at the same time
// ------------------------------------------------------------------------------------------------------------------

/// @return `document` with program.gpu_of_each_run_at_the_same_time given as `gpus`.
json makingRunsAt(const json& document, const json& gpus) { return with(document, "program", "gpu_of_each_run_at_the_same_time", gpus); }

/// @return What loading the ordinary document, with its runs made at the same time on `gpus`, says is wrong with it, or an empty string.
std::string problemsOfRunsAt(const json& gpus) { return problemsOf(makingRunsAt(fullDocument(), gpus)); }

/// The list of the GPUs of the runs is an optional list of whole numbers in the program section, null unless the file gives it, and the name that the program's code refers to it by is the setting's.
TEST(ConfigSchemaTest, TheRunsAtTheSameTimeAreAnOptionalListOfWholeNumbersInTheProgramSection) {
    const Setting* setting = config_schema::findSetting("program", "gpu_of_each_run_at_the_same_time");
    ASSERT_NE(setting, nullptr);
    EXPECT_EQ(setting->path(), kRunGpusSetting);
    EXPECT_EQ(setting->kind, ValueKind::WholeNumberList);
    EXPECT_TRUE(setting->mayBeNull);
    EXPECT_FALSE(setting->isRequired);
    EXPECT_TRUE(setting->range.contains(0));
    EXPECT_FALSE(setting->range.contains(-1));
    EXPECT_FALSE(load(fullDocument()).gpuOfEachRunAtTheSameTime.has_value());
    EXPECT_TRUE(setting->valueOf(load(fullDocument())).is_null());
    EXPECT_TRUE(contains(config_schema::renderSettingHelp(*setting), "list of whole numbers, each at least 0, or null for \"not set\"")) << config_schema::renderSettingHelp(*setting);
}

/// A file that lists the GPUs loads with them in the order given, a GPU may be listed twice, which makes two runs at once on it, and the setting reads back as the list.
TEST(ConfigSchemaTest, AFileThatListsTheGpusOfTheRunsLoadsWithThemInTheOrderGiven) {
    for (const json& gpus : {json::array({0, 1}), json::array({1, 0}), json::array({0, 0}), json::array({2}), json::array({0, 1, 1})}) {
        SCOPED_TRACE(gpus.dump());
        const SimulationConfig config = load(makingRunsAt(fullDocument(), gpus));
        EXPECT_EQ(*config.gpuOfEachRunAtTheSameTime, gpus.get<std::vector<int>>());
        EXPECT_EQ(config.runsAtTheSameTime(), gpus.size());
        EXPECT_EQ(config_schema::findSetting("program", "gpu_of_each_run_at_the_same_time")->valueOf(config), gpus);
    }
}

/// A file that does not list the GPUs makes its runs one after the other, which is one at a time.
TEST(ConfigSchemaTest, AFileThatDoesNotListTheGpusOfTheRunsMakesThemOneAtATime) {
    EXPECT_EQ(SimulationConfig{}.runsAtTheSameTime(), 1u);
    EXPECT_EQ(load(makingRunsAt(fullDocument(), nullptr)).runsAtTheSameTime(), 1u);
}

/// The list may be given with any number of runs, with one, and with none that asks for several: it only says how the runs that the file asks for are made.
TEST(ConfigSchemaTest, TheListOfTheGpusOfTheRunsIsAllowedWhateverTheNumberOfRuns) {
    for (const int runs : {1, 2, 5}) EXPECT_EQ(problemsOf(makingRunsAt(with(fullDocument(), "program", "number_of_runs", runs), json::array({0, 1}))), "") << runs;
}

/// What is not a list of at least one whole number is refused, and the message says what the setting takes and what the file gave.
TEST(ConfigSchemaTest, TheListOfTheGpusOfTheRunsMustBeAListOfAtLeastOneWholeNumber) {
    for (const json& wrong : {json(2), json("0, 1"), json(true), json::array()}) {
        SCOPED_TRACE(wrong.dump());
        EXPECT_TRUE(contains(problemsOfRunsAt(wrong), "program.gpu_of_each_run_at_the_same_time must be a list of whole numbers such as [0, 1], with at least one, but the file gives " + wrong.dump()));
    }
}

/// An entry that is negative or has a fraction is refused, and the message numbers the entry, counting from 1.
TEST(ConfigSchemaTest, EachEntryOfTheListOfTheGpusOfTheRunsMustBeAWholeNumberFromZero) {
    const std::string name = "program.gpu_of_each_run_at_the_same_time, entry ";
    EXPECT_TRUE(contains(problemsOfRunsAt(json::array({0, -1})), name + "2, must be at least 0, but the file gives -1."));
    EXPECT_TRUE(contains(problemsOfRunsAt(json::array({0.5, 1})), name + "1, must be a whole number, but the file gives 0.5 (a number)."));
}

/// The list of the engines of a measurement and the list of the GPUs of the runs are two ways to use several GPUs, which do not combine, and a file that gives both is refused with the way out.
TEST(ConfigSchemaTest, TheListsOfTheEnginesAndOfTheRunsAreNotGivenTogether) {
    const std::string problems = problemsOf(makingRunsAt(measuringOnEnginesAt(fullDocument(), json::array({0, 1})), json::array({0, 1})));
    EXPECT_TRUE(contains(problems, "The file gives both program.gpu_of_each_run_at_the_same_time and lyapunov_exponents.gpu_of_each_engine")) << problems;
    EXPECT_TRUE(contains(problems, "Give one of them, and null for the other.")) << problems;
    EXPECT_EQ(problemsOf(makingRunsAt(askingForAShortMeasurement(fullDocument()), json::array({0, 1}))), "") << "the list of the runs alone makes a measurement per GPU";
    EXPECT_EQ(problemsOf(measuringOnEnginesAt(fullDocument(), json::array({0, 1}))), "") << "the list of the engines alone shares each measurement";
}

/// Fields on two GPUs are no problem for a measurement whose runs are listed, because each run puts every field on its own GPU; without the list the file is refused and is told of the list.
TEST(ConfigSchemaTest, FieldsOnTwoGpusAreNoProblemForAMeasurementWhoseRunsAreListed) {
    const json twoGpus = fullDocumentFor(config_schema::ExampleFor::TwoGpus);
    EXPECT_EQ(problemsOf(makingRunsAt(askingForAShortMeasurement(twoGpus), json::array({0, 1}))), "");
    const std::string problems = problemsOf(askingForAShortMeasurement(twoGpus));
    EXPECT_TRUE(contains(problems, "Or give program.gpu_of_each_run_at_the_same_time, which makes each run on one GPU.")) << problems;
}

/// The list of the GPUs of the runs is of use to a plain run too, and so a file that gives it without the settings of a measurement loads.
TEST(ConfigSchemaTest, TheListOfTheGpusOfTheRunsNeedsNoMeasurement) {
    EXPECT_EQ(problemsOfRunsAt(json::array({0, 1})), "");
    EXPECT_FALSE(load(makingRunsAt(fullDocument(), json::array({0, 1}))).measuresLyapunovExponents());
}

TEST(ConfigSchemaTest, TheSineWaveCountAndTheGridLineFileAreSettingsWithTheOriginalsMeshAsTheirDefault) {
    const SimulationConfig config = load(fullDocument());
    EXPECT_EQ(config.meshSineWaves.x, 1);
    EXPECT_EQ(config.meshSineWaves.y, 1);
    EXPECT_EQ(config.meshSineWaves.z, 1);
    EXPECT_FALSE(config.meshGridLinesFile.has_value());
    const TemporaryFile lines("cfd_schema_lines_for_the_setting_test.txt", evenGridLines(config));
    const SimulationConfig given = load(with(with(fullDocument(), "mesh_sine_distortion_number_of_waves", "y", 3), "mesh",
                                             "read_grid_line_positions_from_this_file", lines.path()));
    EXPECT_EQ(given.meshSineWaves.y, 3);
    EXPECT_EQ(given.meshGridLinesFile, std::optional<std::string>(lines.path()));
}

TEST(ConfigSchemaTest, TheFloatingPointPrecisionIsDoubleUnlessSingleIsChosen) {
    EXPECT_EQ(load(fullDocument()).precision, Precision::Double);
    for (const char* spelling : {"single", "SINGLE", "Single"})
        EXPECT_EQ(load(with(fullDocument(), "numerics", "floating_point_precision", spelling)).precision, Precision::Single) << spelling;
    for (const char* spelling : {"double", "DOUBLE", "Double"})
        EXPECT_EQ(load(with(fullDocument(), "numerics", "floating_point_precision", spelling)).precision, Precision::Double) << spelling;
}

TEST(ConfigSchemaTest, APrecisionThatIsNeitherSingleNorDoubleIsRefusedAndTheMessageListsTheNamesToUse) {
    const std::string problems = problemsOf(with(fullDocument(), "numerics", "floating_point_precision", "half"));
    EXPECT_TRUE(contains(problems, "numerics.floating_point_precision = \"half\" is not valid; it must be one of \"double\", \"single\".")) << problems;
}

TEST(ConfigSchemaTest, TheNumberOfSineWavesIsAtLeastOne) {
    EXPECT_TRUE(contains(problemsOf(with(fullDocument(), "mesh_sine_distortion_number_of_waves", "x", 0)), "mesh_sine_distortion_number_of_waves.x"));
}

TEST(ConfigSchemaTest, MoreSineWavesLowerTheLargestAmplitudeThatKeepsTheGridLinesApart) {
    json document = with(fullDocument(), "mesh", "apply_sine_distortion_before_tanh_clustering", true);
    document = with(document, "mesh_sine_distortion_amplitude", "x", 0.1);
    EXPECT_EQ(problemsOf(document), "") << "one wave tolerates 0.1";
    const std::string problems = problemsOf(with(document, "mesh_sine_distortion_number_of_waves", "x", 2));
    EXPECT_TRUE(contains(problems, "mesh_sine_distortion_amplitude.x is 0.1")) << problems;
    EXPECT_TRUE(contains(problems, "2 wave(s)")) << problems;
}

TEST(ConfigSchemaTest, AGridLineFileThatCannotBeUsedIsReportedByTheCheckOfTheFile) {
    const std::string missing = problemsOf(with(fullDocument(), "mesh", "read_grid_line_positions_from_this_file", testing::TempDir() + "cfd_no_such_lines.txt"));
    EXPECT_TRUE(contains(missing, "mesh.read_grid_line_positions_from_this_file")) << missing;
    EXPECT_TRUE(contains(missing, "cannot open the grid line file")) << missing;

    const TemporaryFile wrongCount("cfd_schema_lines_wrong_count.txt", "x 0 1\ny 0 1\nz 0 1\n");
    const std::string counted = problemsOf(with(fullDocument(), "mesh", "read_grid_line_positions_from_this_file", wrongCount.path()));
    EXPECT_TRUE(contains(counted, "intervals need 102")) << counted;
}

TEST(ConfigSchemaTest, AGridLineFileCannotBeCombinedWithInterpolatingARestartFileOntoThisGrid) {
    json document = with(fullDocument(), "restart", "resume_from_this_restart_file", "old.cfdc");
    document = with(document, "restart", "interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs", true);
    document = with(document, "grid_length", "x", 2);
    document = with(document, "grid_length", "y", 2);
    document = with(document, "grid_length", "z", 2);
    const double aspect = fullDocument()["physics"]["aspect_ratio"].get<double>();
    const double width = fullDocument()["physics"]["width_ratio"].get<double>();
    std::ostringstream lines;
    lines << "x 0 " << aspect / 3 << " " << 2 * aspect / 3 << " " << aspect << "\ny 0 " << width / 3 << " " << 2 * width / 3 << " " << width
          << "\nz 0 0.3333333333333333 0.6666666666666666 1\n";
    const TemporaryFile file("cfd_schema_lines_for_interpolation.txt", lines.str());
    const std::string problems = problemsOf(with(document, "mesh", "read_grid_line_positions_from_this_file", file.path()));
    EXPECT_EQ(problems.find("intervals need"), std::string::npos) << "the file itself is right: " << problems;
    EXPECT_TRUE(contains(problems, "restart file's own grid")) << problems;
}

TEST(ConfigSchemaTest, CrossCheckOfADefaultConfigurationFindsNothing) {
    EXPECT_TRUE(config_schema::crossCheck(SimulationConfig{}).empty());
}

// ------------------------------------------------------------------------------------------------------------------
// The command-line requests
// ------------------------------------------------------------------------------------------------------------------

TEST(ConfigCommandsTest, ArgumentsThatAreNotRequestsAboutTheConfigurationAreLeftForTheSimulation) {
    EXPECT_EQ(runCommand({}).status, -1) << "no argument";
    EXPECT_EQ(runCommand({"config.json"}).status, -1) << "a file name";
    EXPECT_EQ(runCommand({"-x"}).status, -1) << "one dash is not a request";
    const CommandResult none = runCommand({"config.json"});
    EXPECT_EQ(none.out, "");
    EXPECT_EQ(none.err, "");
}

TEST(ConfigCommandsTest, HelpListsEveryRequestAndReturnsZero) {
    const CommandResult result = runCommand({"--help"});
    EXPECT_EQ(result.status, 0);
    EXPECT_EQ(result.out, config_schema::usageText());
    for (const char* request : {"--explain", "--list-settings", "--reference-manual", "program.what_to_do_with_this_file"})
        EXPECT_TRUE(contains(result.out, request)) << request;
    EXPECT_EQ(result.err, "");
}

/// A file is acted on by giving the program its name and nothing else, whatever is to be done with it: the file says so. The two requests that took a file's name after a
/// flag are gone, and asking for one is refused like any request the program does not know.
TEST(ConfigCommandsTest, ThereIsNoRequestThatActsOnAFileButGivingItsName) {
    const std::string usage = config_schema::usageText();
    for (const char* request : {"--check-config", "--measure-speed"}) {
        EXPECT_FALSE(contains(usage, request)) << request;
        const CommandResult result = runCommand({request, "config.json"});
        EXPECT_EQ(result.status, 1) << request;
        EXPECT_EQ(result.out, "");
        EXPECT_TRUE(contains(result.err, std::string("Unrecognized or incomplete request \"") + request + "\".")) << result.err;
    }
}

/// A run is given its configuration file and nothing else. The file says which GPUs it uses, so no request is told how many the computer has, and the two
/// default files are run by their names like any other.
TEST(ConfigCommandsTest, NoRequestIsToldHowManyGpusTheComputerHas) {
    const std::string usage = config_schema::usageText();
    for (const char* word : {"--example-config", "one-gpu", "two-gpus"}) EXPECT_FALSE(contains(usage, word)) << word;
    for (const char* word : {"one-gpu", "two-gpus"}) {
        const CommandResult result = runCommand({"--example-config", word});
        EXPECT_EQ(result.status, 1) << "the request that took " << word << " no longer exists";
        EXPECT_EQ(result.out, "");
    }
    EXPECT_TRUE(contains(usage, config_schema::exampleFileName(config_schema::ExampleFor::OneGpu))) << "the usage says where to start from";
    EXPECT_TRUE(contains(usage, config_schema::exampleFileName(config_schema::ExampleFor::TwoGpus)));
}

TEST(ConfigCommandsTest, TheListingAndTheManualAreWhatTheRenderersProduce) {
    CommandResult result = runCommand({"--list-settings"});
    EXPECT_EQ(result.status, 0);
    EXPECT_EQ(result.out, config_schema::renderSettingList());
    result = runCommand({"--reference-manual"});
    EXPECT_EQ(result.status, 0);
    EXPECT_EQ(result.out, config_schema::renderReferenceMarkdown());
}

TEST(ConfigCommandsTest, ExplainPrintsEverySettingThatMentionsTheWordAndSaysSoWhenNoneDoes) {
    CommandResult result = runCommand({"--explain", "Iprint"});
    EXPECT_EQ(result.status, 0);
    EXPECT_EQ(result.out, config_schema::renderSearch("Iprint"));
    result = runCommand({"--explain", "qqqqzzzz"});
    EXPECT_EQ(result.status, 0) << "finding nothing is an answer, not an error";
    EXPECT_TRUE(contains(result.out, "No setting mentions \"qqqqzzzz\"."));
}

TEST(ConfigCommandsTest, AFileThatSaysToCheckItIsAcceptedForBothExampleFilesAndShowsEverySetting) {
    for (config_schema::ExampleFor machine : bothMachines()) {
        SCOPED_TRACE(config_schema::exampleFileName(machine));
        const TemporaryFile file("cfd_schema_test_example.json", sayingTo("check", config_schema::renderExampleConfig(machine)));
        const CommandResult result = runFile(file.path(), testing::TempDir());
        EXPECT_EQ(result.status, 0) << result.err << "a file is valid wherever it is checked; whether this computer can run it is for the report to say";
        EXPECT_TRUE(contains(result.out, file.path() + " is a valid configuration.")) << result.out;
        EXPECT_EQ(result.err, "");
        for (const Setting& setting : config_schema::allSettings()) EXPECT_TRUE(contains(result.out, "  " + setting.name + " = ")) << setting.path();
    }
}

TEST(ConfigCommandsTest, AFileThatSaysToCheckItShowsTheValueOfASettingThatItLeavesOutWithoutComment) {
    json minimal = with(fullDocument(), "program", "what_to_do_with_this_file", "check");
    minimal.erase("restart");
    const TemporaryFile file("cfd_schema_test_minimal.json", minimal.dump(2));
    const CommandResult result = runFile(file.path(), testing::TempDir());
    EXPECT_EQ(result.status, 0) << result.err;
    EXPECT_TRUE(contains(result.out, "write_checkpoint_every_this_many_time_steps = 1000\n")) << result.out;
    EXPECT_TRUE(contains(result.out, "[grid_length]\n  x = 100\n")) << result.out;
    EXPECT_FALSE(contains(result.out, "(default)") || contains(result.out, "(from the file)")) << result.out;
}

TEST(ConfigCommandsTest, AFileThatSaysToCheckItIsRefusedWhenBadListingEveryProblemAndReturnsOne) {
    json broken = with(fullDocument(), "program", "what_to_do_with_this_file", "check");
    broken["grid_length"]["x"] = 1;
    broken["physics"]["prandtl"] = "slow";
    const TemporaryFile file("cfd_schema_test_broken.json", broken.dump(2));
    const CommandResult result = runFile(file.path(), testing::TempDir());
    EXPECT_EQ(result.status, 1);
    EXPECT_EQ(result.out, "");
    EXPECT_TRUE(contains(result.err, "Config error: " + file.path() + " has 2 problems:")) << result.err;
    EXPECT_TRUE(contains(result.err, "grid_length.x must be at least 2")) << result.err;
    EXPECT_TRUE(contains(result.err, "physics.prandtl must be a number")) << result.err;
}

TEST(ConfigCommandsTest, AFileThatSaysTheEarlierValueForMeasuringWithoutTheSettingsIsRefusedAndNothingIsMeasured) {
    const TemporaryFile file("cfd_schema_test_lyapunov.json", askingTheEarlierWayToMeasure(fullDocument(), false).dump(2));
    const CommandResult result = runFile(file.path(), testing::TempDir());
    EXPECT_EQ(result.status, 1);
    EXPECT_EQ(result.out, "");
    EXPECT_TRUE(contains(result.err, "Config error: " + file.path() + " has 1 problem:")) << result.err;
    EXPECT_TRUE(contains(result.err, "lyapunov_exponents.number_of_exponents_to_find")) << result.err;
}

TEST(ConfigCommandsTest, AFileThatCannotBeOpenedIsNamedInTheConfigurationError) {
    const CommandResult result = runFile(testing::TempDir() + "cfd_schema_test_no_such_file.json", testing::TempDir());
    EXPECT_EQ(result.status, 1);
    EXPECT_TRUE(contains(result.err, "Could not open config file: " + testing::TempDir() + "cfd_schema_test_no_such_file.json")) << result.err;
}

TEST(ConfigCommandsTest, AnUnknownOrIncompleteRequestPrintsTheUsageAndReturnsOne) {
    for (const std::vector<std::string>& arguments : std::vector<std::vector<std::string>>{
             {"--bogus"}, {"--check-config"}, {"--explain"}, {"--list-settings", "extra"}, {"--example-config"}, {"--example-config", "extra"},
             {"--example-config", "three-gpus"}, {"--example-config", "one-gpu", "extra"}, {"--reference-manual", "a", "b"}, {"--explain", "a", "b"},
             {"--check-config", "a.json"}, {"--measure-speed", "a.json"}}) {
        SCOPED_TRACE(arguments.front() + (arguments.size() > 1 ? " ..." : ""));
        const CommandResult result = runCommand(arguments);
        EXPECT_EQ(result.status, 1);
        EXPECT_EQ(result.out, "");
        EXPECT_TRUE(contains(result.err, "Unrecognized or incomplete request \"" + arguments.front() + "\".")) << result.err;
        EXPECT_TRUE(contains(result.err, config_schema::usageText())) << "the usage follows, so the person sees what was meant";
    }
}

namespace {

/**
 * @param name What to call the file.
 * @param text What the file holds.
 * @return The path of a file with that name, holding `text`, in the temporary folder, where it is left for a person to copy.
 */
std::string leftInTheTemporaryFolder(const std::string& name, const std::string& text) {
    const std::string path = testing::TempDir() + name;
    std::ofstream(path, std::ios::binary) << text;
    return path;
}

} // namespace

/// Every wall has a setting of its own, so a file can give the two walls of an axis different kinds.
TEST(ConfigSchemaTest, TheTwoWallsOfAnAxisTakeTheirOwnKinds) {
    json document = fullDocument();
    for (const char* axis : {"x", "y", "z"}) {
        document["temperature_boundary"][std::string(axis) + "1"] = "dirichlet";
        document["temperature_boundary"][std::string(axis) + "2"] = "neumann";
        document["electric_potential_boundary"][std::string(axis) + "1"] = "neumann";
        document["electric_potential_boundary"][std::string(axis) + "2"] = "dirichlet";
    }
    const SimulationConfig config = load(document);
    for (size_t axis = 0; axis < 3; ++axis) {
        EXPECT_EQ(config.temperatureBoundaries.low[axis], BoundaryKind::Dirichlet);
        EXPECT_EQ(config.temperatureBoundaries.high[axis], BoundaryKind::Neumann);
        EXPECT_EQ(config.potentialBoundaries.low[axis], BoundaryKind::Neumann);
        EXPECT_EQ(config.potentialBoundaries.high[axis], BoundaryKind::Dirichlet);
    }
}

/// Each velocity component has a GPU section of its own, found under gpu.velocity by the letter of its axis.
TEST(ConfigSchemaTest, EachVelocityComponentIsPlacedUnderGpuVelocityAndItsAxis) {
    json document = fullDocument();
    for (size_t axis = 0; axis < 3; ++axis) {
        json& component = document["gpu"]["velocity"][std::string(1, "xyz"[axis])];
        component["gpu_index_that_holds_and_solves_this_field"] = (int)axis + 1;
        component["use_thomas_algorithm_instead_of_eigendecomposition_along_y"] = axis == 1;
    }
    const config_schema::LoadedConfig loaded = config_schema::loadConfig(document.dump(), "the test");
    for (size_t axis = 0; axis < 3; ++axis) {
        SCOPED_TRACE(std::string(1, "xyz"[axis]));
        EXPECT_EQ(loaded.config.gpuVelocity[axis].device, (int)axis + 1);
        EXPECT_EQ(loaded.config.gpuVelocity[axis].useThomasAlgorithm, axis == 1);
        EXPECT_TRUE(loaded.settingsGivenByFile.count(std::string("gpu.velocity.") + "xyz"[axis] + ".gpu_index_that_holds_and_solves_this_field"));
    }
}

/// The two files are run by their names, and they are copies of what the table of settings renders; a copy that has fallen behind it would tell Alex something untrue.
TEST(ShippedConfigFilesTest, TheTwoDefaultConfigFilesAreWhatTheTableOfSettingsRenders) {
    for (config_schema::ExampleFor machine : bothMachines()) {
        const std::string shipped = wholeFile(shippedExampleFilePath(machine));
        ASSERT_NE(shipped.rfind("COULD NOT OPEN", 0), 0u) << shipped;
        const std::string rendered = config_schema::renderExampleConfig(machine);
        if (shipped == rendered) continue;
        const std::string where = "docs/cfdSolver/exampleConfigs/" + config_schema::exampleFileName(machine);
        const std::string current = leftInTheTemporaryFolder(config_schema::exampleFileName(machine), rendered);
        ADD_FAILURE() << where << " is not what the table of settings renders. The current text is in " << current << "; copy it over the shipped file with: cp " << current << " " << where;
    }
}

/// Either default file is run by its name, as any configuration is, so each says to run: a file that Alex copies and edits runs the simulation until he asks otherwise.
TEST(ShippedConfigFilesTest, EachDefaultConfigFileGivesProgramWhatToDoWithThisFileAsRun) {
    for (config_schema::ExampleFor machine : bothMachines()) {
        SCOPED_TRACE(config_schema::exampleFileName(machine));
        const config_schema::LoadedConfig loaded = config_schema::loadConfigFile(shippedExampleFilePath(machine));
        EXPECT_EQ(loaded.config.whatToDo, WhatToDo::Run);
        EXPECT_TRUE(loaded.settingsGivenByFile.count("program.what_to_do_with_this_file")) << "the file gives the setting, so Alex can see that it is there";
    }
}

/// What the program does with the line that marks where its part of a document begins, which is how the README is kept to the table of settings.
TEST(ReferenceManualInADocumentTest, WhatTheAuthorWroteIsKeptAndWhatFollowedTheMarkerIsReplaced) {
    const std::string written = "# A document\n\nWritten by hand.\n\n" + config_schema::referenceManualMarker() + "\n";
    EXPECT_EQ(config_schema::withTheReferenceManual(written + "\nSettings that were there before.\n"), written + "\n" + config_schema::renderReferenceMarkdown());
    EXPECT_EQ(config_schema::withTheReferenceManual(written), written + "\n" + config_schema::renderReferenceMarkdown()) << "nothing may follow the marker";
}

TEST(ReferenceManualInADocumentTest, ApplyingItAgainChangesNothing) {
    const std::string once = config_schema::withTheReferenceManual("Text.\n\n" + config_schema::referenceManualMarker() + "\n");
    EXPECT_EQ(config_schema::withTheReferenceManual(once), once);
}

TEST(ReferenceManualInADocumentTest, ADocumentWithoutTheMarkerOnALineOfItsOwnIsRefusedAndTheMessageShowsTheLineThatIsWanted) {
    const std::string marker = config_schema::referenceManualMarker();
    for (const std::string& document : std::vector<std::string>{"No marker here.\n", "Text\nbefore " + marker + "\n", "Text\n" + marker + " after\n", "Text\n" + marker}) {
        SCOPED_TRACE(document);
        try {
            config_schema::withTheReferenceManual(document);
            ADD_FAILURE() << "the document was accepted";
        } catch (const std::runtime_error& problem) {
            EXPECT_TRUE(contains(problem.what(), marker)) << problem.what();
        }
    }
}

TEST(ReferenceManualInADocumentTest, ADocumentThatHasTheMarkerTwiceIsRefusedBecauseItDoesNotSayWhichIsMeant) {
    const std::string marker = config_schema::referenceManualMarker();
    EXPECT_THROW(config_schema::withTheReferenceManual("A\n" + marker + "\nB\n" + marker + "\nC\n"), std::runtime_error);
}

/// `cfdSolver --reference-manual <file>` is how the README is regenerated, so it must change the file as `withTheReferenceManual` says and nothing else, and say so
/// when it cannot, without touching the file.
TEST(ConfigCommandsTest, ARequestForTheReferenceManualWithAFileRewritesTheSettingsInThatFile) {
    const std::string before = "# Title\n\nWritten by hand.\n\n" + config_schema::referenceManualMarker() + "\n\nOld settings.\n";
    const TemporaryFile file("cfd_schema_test_readme.md", before);
    const CommandResult result = runCommand({"--reference-manual", file.path()});
    EXPECT_EQ(result.status, 0) << result.err;
    EXPECT_TRUE(contains(result.out, file.path() + " now holds the reference manual of every setting")) << result.out;
    EXPECT_EQ(result.err, "");
    EXPECT_EQ(wholeFile(file.path()), config_schema::withTheReferenceManual(before));
    EXPECT_FALSE(std::filesystem::exists(file.path() + ".new")) << "the new text is moved over the file, not left beside it";
}

TEST(ConfigCommandsTest, ARequestForTheReferenceManualWithAFileThatCannotBeOpenedNamesItAndReturnsOne) {
    const std::string path = testing::TempDir() + "cfd_schema_test_no_such_readme.md";
    const CommandResult result = runCommand({"--reference-manual", path});
    EXPECT_EQ(result.status, 1);
    EXPECT_EQ(result.out, "");
    EXPECT_TRUE(contains(result.err, "Cannot open " + path)) << result.err;
}

TEST(ConfigCommandsTest, ARequestForTheReferenceManualWithAFileThatLacksTheMarkerLeavesTheFileAsItWasAndReturnsOne) {
    const std::string before = "# Title\n\nNo marker here.\n";
    const TemporaryFile file("cfd_schema_test_no_marker.md", before);
    const CommandResult result = runCommand({"--reference-manual", file.path()});
    EXPECT_EQ(result.status, 1);
    EXPECT_EQ(result.out, "");
    EXPECT_TRUE(contains(result.err, config_schema::referenceManualMarker())) << result.err;
    EXPECT_EQ(wholeFile(file.path()), before);
}

TEST(ShippedConfigFilesTest, TheTwoDefaultConfigFilesLoadThroughTheEntryPointTheProgramUses) {
    for (config_schema::ExampleFor machine : bothMachines()) {
        SCOPED_TRACE(config_schema::exampleFileName(machine));
        SimulationConfig config;
        ASSERT_NO_THROW(config = SimulationConfig::loadFromFile(shippedExampleFilePath(machine)));
        EXPECT_EQ(config.gridIntervals.x, 100);
        EXPECT_EQ(config.gridIntervals.z, 100);
        EXPECT_FALSE(config.restartFile.has_value());
    }
}

/// The file for one GPU runs on a computer with one GPU, where every field has to be on GPU 0; the file for two GPUs is the placement that measured fastest.
TEST(ShippedConfigFilesTest, TheDefaultConfigFileForOneGpuUsesOnlyTheFirstGpuAndTheOneForTwoUsesBoth) {
    const SimulationConfig one = SimulationConfig::loadFromFile(shippedExampleFilePath(config_schema::ExampleFor::OneGpu));
    const SimulationConfig two = SimulationConfig::loadFromFile(shippedExampleFilePath(config_schema::ExampleFor::TwoGpus));
    EXPECT_EQ(one.fieldDevices(), std::set<int>({0}));
    EXPECT_EQ(two.fieldDevices(), std::set<int>({0, 1}));
    EXPECT_EQ(two.gpuTemperature.device, 1);
    EXPECT_EQ(two.gpuVelocity.x.device, 0);
    EXPECT_EQ(two.gpuVelocity.y.device, 1);
    EXPECT_EQ(two.gpuVelocity.z.device, 0);
    EXPECT_EQ(two.gpuPressure.device, 1);
    EXPECT_EQ(two.gpuPotential.device, 0);
}

namespace {

/// @brief A Markdown file split into its prose and its fenced blocks.
struct MarkdownFile {
    std::string prose;                                       ///< Everything outside the fenced blocks.
    std::vector<std::pair<std::string, std::string>> blocks; ///< Each fenced block: the word after its opening fence (`sh`, `json`, or nothing), and its text.
};

/**
 * @param text A Markdown file. A fence is a line that begins, after any indentation, with three backticks.
 * @return The file split into prose and fenced blocks.
 */
MarkdownFile splitFences(const std::string& text) {
    MarkdownFile file;
    std::istringstream lines(text);
    std::string line, language, block;
    bool inBlock = false;
    while (std::getline(lines, line)) {
        const size_t first = line.find_first_not_of(" \t");
        const bool isFence = first != std::string::npos && line.compare(first, 3, "```") == 0;
        if (!isFence) {
            (inBlock ? block : file.prose) += line + "\n";
            continue;
        }
        if (inBlock) {
            file.blocks.emplace_back(language, block);
            block.clear();
        } else {
            language = line.substr(first + 3);
        }
        inBlock = !inBlock;
    }
    EXPECT_FALSE(inBlock) << "a fenced block is opened and never closed";
    return file;
}

/// @brief How many names of each kind a documentation file was found to use, every one of which exists.
struct NamesChecked {
    int paths = 0;      ///< Settings and sections written with their section, such as `restart.resume_from_this_restart_file`.
    int bareNames = 0;  ///< Settings written by their long name alone.
    int requests = 0;   ///< Requests of the program, such as `cfdSolver --explain thomas`.
};

/**
 * @param prose The text of a documentation file outside its fenced blocks, in which every `code span` is read.
 * @param fileName What to call the file in failure messages.
 * @param namesOfOtherTools Code spans that are not this program's and are to be passed over, such as the name of a CMake target.
 * @return How many names of each kind the file uses. A failure is recorded for each one that is not what the program has: a request such
 * as `--explain` that the usage text does not list, a path that is neither a setting nor a section, a long name that no setting is called.
 */
NamesChecked checkEveryNameIn(const std::string& prose, const std::string& fileName, const std::set<std::string>& namesOfOtherTools) {
    const std::string usage = config_schema::usageText();
    NamesChecked found;
    size_t at = 0;
    while ((at = prose.find('`', at)) != std::string::npos) {
        const size_t end = prose.find('`', at + 1);
        if (end == std::string::npos) {
            ADD_FAILURE() << fileName << ": a backtick opens a code span that nothing closes";
            break;
        }
        const std::string span = prose.substr(at + 1, end - at - 1);
        at = end + 1;
        if (namesOfOtherTools.count(span)) continue;

        const size_t request = span.find("--");
        if (request != std::string::npos && (span.rfind("cfdSolver ", 0) == 0 || request == 0)) {
            const std::string word = span.substr(request, span.find(' ', request) - request);
            EXPECT_NE(usage.find(word), std::string::npos) << fileName << " uses the request " << word << ", which the usage text does not list";
            ++found.requests;
            continue;
        }

        const bool isDotted = span.find('.') != std::string::npos && span.front() != '.' && span.back() != '.' &&
            span.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_.*") == std::string::npos;
        const std::string extension = span.substr(span.rfind('.') + 1);
        const bool isFileName = extension == "json" || extension == "md" || extension == "cfdc" || extension == "dat" || extension == "ddd" ||
            extension == "out" || extension == "txt";
        if (isDotted && !isFileName) {
            const size_t wildcard = span.find('*');
            if (wildcard != std::string::npos) {
                const std::string prefix = span.substr(0, wildcard);
                bool anySettingStartsThatWay = false;
                for (const auto& setting : config_schema::allSettings()) anySettingStartsThatWay |= setting.path().rfind(prefix, 0) == 0;
                EXPECT_TRUE(anySettingStartsThatWay) << fileName << ": no setting's path begins with " << prefix;
            } else {
                const size_t lastDot = span.rfind('.');
                const bool isSetting = lastDot != std::string::npos && config_schema::findSetting(span.substr(0, lastDot), span.substr(lastDot + 1)) != nullptr;
                EXPECT_TRUE(isSetting || config_schema::findSection(span) != nullptr) << fileName << " names " << span << ", which is neither a setting nor a section";
            }
            ++found.paths;
            continue;
        }

        const bool looksLikeALongName = span.size() >= 12 && span.find('_') != std::string::npos &&
            span.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") == std::string::npos;
        if (looksLikeALongName) {
            bool exists = false;
            for (const auto& setting : config_schema::allSettings()) exists |= setting.name == span;
            EXPECT_TRUE(exists) << fileName << " names " << span << ", which no setting is called";
            ++found.bareNames;
        }
    }
    return found;
}

/// @return The text of a document that ships in the folder docs/cfdSolver of the project; the test fails if it cannot be opened.
std::string shippedDocument(const std::string& name) {
    const std::string text = wholeFile(solverDocumentPath(name));
    EXPECT_NE(text.rfind("COULD NOT OPEN", 0), 0u) << text;
    return text;
}

/// @return The part of a document that its author wrote: everything before the line that marks where the program's part begins. The test fails if there is no such line.
std::string handWrittenPartOf(const std::string& document) {
    const size_t marker = document.find(config_schema::referenceManualMarker());
    EXPECT_NE(marker, std::string::npos) << "the document has no line that reads: " << config_schema::referenceManualMarker();
    return document.substr(0, marker);
}

/// Where the default files are, from the project root, as the documents write it.
const std::string kDefaultFilesFolderAsTheDocumentsWriteIt = "docs/cfdSolver/exampleConfigs/";

} // namespace

/**
 * The README tells Alex where each line of the original's Conv.dat went and how to run what he builds, so a name in it that the program does not have would send
 * him looking for a setting that is not there. Every `code span` that its author wrote is read: a request such as `--explain`, a path in a section of the file
 * such as `restart.resume_from_this_restart_file`, and a setting written by its long name alone must each exist. What the program writes below the marker is
 * made from the table of settings, so it cannot name anything that is not there, and is not read. The commands that the README shows in its blocks of shell are
 * read as well, since a request that the program lacks fails the same way there. The thresholds below only make sure that the reading has found the names it is
 * meant to find.
 */
TEST(ShippedConfigFilesTest, TheReadmeNamesOnlySettingsSectionsAndRequestsThatExist) {
    const MarkdownFile readme = splitFences(handWrittenPartOf(shippedDocument("README_Alex_CFD_ENGINE.md")));
    const std::set<std::string> theBuildsOwnNames = {"run_unit_tests", "run_benchmarks", "--target", "--gtest_filter=..."};
    const NamesChecked found = checkEveryNameIn(readme.prose, "README_Alex_CFD_ENGINE.md", theBuildsOwnNames);
    EXPECT_GE(found.paths, 50) << "the README should name most settings by path; the reading of it has probably gone wrong";
    EXPECT_GE(found.requests, 2);
    EXPECT_GE(found.bareNames, 1);

    const std::string usage = config_schema::usageText();
    int commandsInBlocks = 0;
    for (const auto& block : readme.blocks) {
        if (block.first != "sh") continue;
        std::istringstream lines(block.second);
        std::string line;
        while (std::getline(lines, line)) {
            const size_t request = line.find("cfdSolver --");
            if (request == std::string::npos) continue;
            const size_t from = request + std::string("cfdSolver ").size();
            const std::string word = line.substr(from, line.find(' ', from) - from);
            EXPECT_NE(usage.find(word), std::string::npos) << "the README runs the request " << word << ", which the usage text does not list";
            ++commandsInBlocks;
        }
    }
    EXPECT_GE(commandsInBlocks, 2);
}

/**
 * The README gives Alex the two default files to run as they are and to write his own files by, one for a computer with one GPU and one for a computer with two,
 * so a default file that it does not name leaves him without his starting point, and one that is not in the project, or that the program does not accept, fails him
 * before anything else can. The README names each by its place from the project root, in a span of code.
 */
TEST(ShippedConfigFilesTest, TheReadmeNamesTheDefaultFileOfEachMachineAndTheProgramAcceptsIt) {
    const std::string prose = splitFences(handWrittenPartOf(shippedDocument("README_Alex_CFD_ENGINE.md"))).prose;
    for (config_schema::ExampleFor machine : bothMachines()) {
        const std::string place = kDefaultFilesFolderAsTheDocumentsWriteIt + config_schema::exampleFileName(machine);
        EXPECT_NE(prose.find("`" + place + "`"), std::string::npos) << "the README should name " << place << " in a span of code";
        EXPECT_TRUE(std::filesystem::exists(projectFilePath(place))) << "the README names " << place << ", which is not in the project";
        EXPECT_NO_THROW(config_schema::loadConfigFile(projectFilePath(place))) << "the README names " << place << ", which the program does not accept";
    }
}

/**
 * The settings in the README are not written by hand: the program writes them from its table, below a line that marks where they begin, so that they cannot say
 * anything that the program does not. The README as it ships is therefore its own regeneration: what the author wrote above the marker stays, and what follows
 * the marker is what the program prints.
 */
TEST(ShippedConfigFilesTest, TheSettingsInTheReadmeAreWhatTheProgramPrints) {
    const std::string shipped = shippedDocument("README_Alex_CFD_ENGINE.md");
    std::string regenerated;
    ASSERT_NO_THROW(regenerated = config_schema::withTheReferenceManual(shipped));
    EXPECT_TRUE(shipped == regenerated) << "The settings in docs/cfdSolver/README_Alex_CFD_ENGINE.md are not what the program prints. Regenerate them with: "
                                           "cfdSolver --reference-manual docs/cfdSolver/README_Alex_CFD_ENGINE.md";
}

/// Alex reads the README from the top until the code runs, so its sections come in the order of that need: how to build the program, how to run it, the files that
/// are there to start from, where the lines of the original's Conv.dat went, and last the settings, which the program writes below the marker.
TEST(ShippedConfigFilesTest, TheReadmeGoesFromHowToCompileToHowToRunToTheExistingFilesToEverySetting) {
    const std::string readme = shippedDocument("README_Alex_CFD_ENGINE.md");
    size_t after = 0;
    for (const std::string heading : {"\n## 1. Compile", "\n## 2. Run", "\n## 3. The JSON files that already exist", "\n## 4. Where each line", "\n## 5. The settings"}) {
        const size_t at = readme.find(heading, after);
        ASSERT_NE(at, std::string::npos) << "the README has no heading that begins " << heading.substr(1) << " after the one before it";
        after = at + 1;
    }
    const size_t marker = readme.find(config_schema::referenceManualMarker());
    ASSERT_NE(marker, std::string::npos) << "the README has no marker line";
    EXPECT_GT(marker, after) << "the settings come under the heading of section 5, which is the last";
}

namespace {

/**
 * Checks that the example file for `machine` says, above every setting that it shows with a value other than the setting's own starting value, why it does.
 * @param minimumThatDiffer How many settings the file must show such a value for; fewer would mean that the check has found nothing to check.
 */
void expectTheExampleSaysWhyItShowsEachValueThatDiffersFromTheSettingsOwn(config_schema::ExampleFor machine, int minimumThatDiffer) {
    SCOPED_TRACE(config_schema::exampleFileName(machine));
    const std::string example = config_schema::renderExampleConfig(machine);
    int settingsThatDiffer = 0;
    for (const Setting& setting : config_schema::allSettings()) {
        if (setting.isRequired || setting.exampleValueFor(machine) == setting.valueOf(SimulationConfig{})) continue;
        ++settingsThatDiffer;
        EXPECT_FALSE(setting.exampleReasonFor(machine).empty()) << setting.path() << " shows another value and does not say why";
        EXPECT_TRUE(printsSentence(example, setting.exampleReasonFor(machine))) << setting.path();
    }
    EXPECT_GE(settingsThatDiffer, minimumThatDiffer);
}

/// @return `text` in lower case.
std::string lower(std::string text) {
    for (char& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return text;
}

/// @return `text` with the names of the two example files taken out, which are the one place that the word default stays.
std::string withoutTheNamesOfTheExampleFiles(std::string text) {
    for (config_schema::ExampleFor machine : {config_schema::ExampleFor::OneGpu, config_schema::ExampleFor::TwoGpus}) {
        const std::string name = config_schema::exampleFileName(machine);
        for (size_t at; (at = text.find(name)) != std::string::npos;) text.erase(at, name.size());
    }
    return text;
}

} // namespace

/// An example file says why it shows a value other than a setting's own starting value, and says nothing of defaults.
TEST(ShippedConfigFilesTest, TheFileForOneGpuSaysWhyItShowsEachValueThatDiffersFromTheSettingsOwn) {
    expectTheExampleSaysWhyItShowsEachValueThatDiffersFromTheSettingsOwn(config_schema::ExampleFor::OneGpu, 4);
}

TEST(ShippedConfigFilesTest, TheFileForTwoGpusSaysWhyItShowsEachValueThatDiffersFromTheSettingsOwn) {
    expectTheExampleSaysWhyItShowsEachValueThatDiffersFromTheSettingsOwn(config_schema::ExampleFor::TwoGpus, 1);
}

/// Alex edits values and deletes nothing, so what he reads beside them says nothing of defaults, of required settings or of leaving a setting out. The reference says it.
TEST(ShippedConfigFilesTest, TheExampleFilesAndTheListOfSettingsSayNothingOfDefaultsOrOfRequiredSettings) {
    std::vector<std::string> texts{config_schema::renderSettingList()};
    for (config_schema::ExampleFor machine : {config_schema::ExampleFor::OneGpu, config_schema::ExampleFor::TwoGpus})
        texts.push_back(config_schema::renderExampleConfig(machine));
    for (const std::string& text : texts) {
        const std::string lowered = withoutTheNamesOfTheExampleFiles(lower(text));
        for (const std::string& word : {"default", "required", "delete", "leave out", "left out"}) {
            const size_t at = lowered.find(word);
            EXPECT_EQ(at, std::string::npos) << "\"" << word << "\" in: " << (at == std::string::npos ? "" : lowered.substr(at > 80 ? at - 80 : 0, 160));
        }
    }
}

/// The file for two GPUs is the default placement, so it shows the default GPU of every field; the file for one GPU differs in exactly the three fields that default to GPU 1.
TEST(ShippedConfigFilesTest, TheFileForOneGpuDiffersFromTheDefaultPlacementInTheThreeFieldsThatDefaultToTheSecondGpu) {
    std::set<std::string> movedToTheFirstGpu;
    for (const Setting& setting : config_schema::allSettings()) {
        if (setting.name != "gpu_index_that_holds_and_solves_this_field") continue;
        const json defaultValue = setting.valueOf(SimulationConfig{});
        EXPECT_EQ(setting.exampleValueFor(config_schema::ExampleFor::TwoGpus), defaultValue) << setting.path();
        if (setting.exampleValueFor(config_schema::ExampleFor::OneGpu) != defaultValue) movedToTheFirstGpu.insert(setting.section);
    }
    EXPECT_EQ(movedToTheFirstGpu, (std::set<std::string>{"gpu.temperature", "gpu.velocity.y", "gpu.pressure"}));
}
