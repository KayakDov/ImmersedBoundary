/**
 * @file SimulationConfigSchema.h
 * @ingroup cfd_solver
 * @brief The table of every setting the JSON file can hold.
 *
 * Alex edits the JSON file and never the C++, so the file is the program's whole user interface. This
 * table is its single source of truth. Each entry carries a setting's long name, the Fortran
 * variable it replaces, its range, and its documentation. The loader,
 * the error messages, `--explain`, `--list-settings`, the generated reference manual and the
 * annotated example file all read this table, so none of them can drift from the others or from the
 * defaults in SimulationConfig.
 */

#ifndef CFDSOLVER_SIMULATIONCONFIGSCHEMA_H
#define CFDSOLVER_SIMULATIONCONFIGSCHEMA_H

#include <functional>
#include <optional>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

#include "SimulationConfig.h"
#include "src/third_party/json.hpp"

namespace config_schema {

/// @brief The kind of JSON value a setting holds.
enum class ValueKind { WholeNumber, RealNumber, WholeNumberOrOff, RealNumberOrOff, Switch, Text, RealNumberList, WholeNumberList, Choice, StartingValue, NumberOrRange };

/// @return Whether a setting of `kind` is false or a number, which reads the number 0 as false.
constexpr bool isFalseOrANumber(ValueKind kind) { return kind == ValueKind::WholeNumberOrOff || kind == ValueKind::RealNumberOrOff; }

/// @return Whether `value`, as a file gives it, is the false of a setting that is false or a number: false, or the number 0 however it is written.
bool readsAsFalse(const nlohmann::json& value);

/// @brief The kind of computer an example file is written for.
enum class ExampleFor { OneGpu, TwoGpus };

/// @brief One legal value of a setting that picks from a list.
struct ChoiceOption {
    std::string name;            ///< The value as the documentation writes it.
    std::string meaning;         ///< What choosing it does; empty when its name says it.
    bool takesARunCount = false; ///< Whether a number of runs may follow its name in brackets, as in run(8).
};

/// @brief The values a number may take.
struct Range {
    std::optional<double> lowest;   ///< Smallest allowed value, if bounded below.
    bool lowestIsAllowed = true;    ///< Whether `lowest` itself is allowed.
    std::optional<double> highest;  ///< Largest allowed value, if bounded above.
    bool highestIsAllowed = true;   ///< Whether `highest` itself is allowed.

    /// @return Whether `value` lies in the range.
    bool contains(double value) const;

    /// @return The range in words, such as "at least 2"; empty when unbounded.
    std::string describe() const;
};

/// @return The name that a value of a choice begins with: the value without the brackets that may end it and what they hold, and without the spaces at either end; "run" for "run(8)".
std::string nameBeforeTheBrackets(const std::string& value);

/**
 * @param value The value of a choice: the name of an option, or the name and a number of runs in brackets, such as "run(8)".
 * @return The number of runs in the brackets; 1 if there are none.
 * @throws std::invalid_argument if the brackets are not closed, or hold no whole number of at least 1 that an int can hold.
 */
int runCountOf(const std::string& value);

/// @brief One setting of the JSON file.
struct Setting {
    std::string section;                   ///< Dotted path of the section that holds it, such as "gpu.velocity.y".
    std::string name;                      ///< Its long name.
    ValueKind kind = ValueKind::Text;      ///< The JSON type it holds.
    bool isRequired = false;               ///< Whether a file must give it.
    bool mayBeNull = false;                ///< Whether `null` means "not set".
    Range range;                           ///< Allowed values, for numbers.
    std::vector<ChoiceOption> choices;     ///< Allowed values, for choices.
    std::string fortranOrigin;             ///< The original's variable and where it sits; empty when the setting is new.
    std::string summary;                   ///< One sentence on what it does that its name and its Fortran origin do not say; empty when they say it all.
    std::string details;                   ///< What else a reader needs, in paragraphs separated by blank lines; empty when there is nothing.
    std::string cost;                      ///< What it costs in time or memory; empty when it costs nothing.
    nlohmann::json exampleValue;           ///< What the example files show; the default unless the setting is required or the example is chosen.
    std::string exampleReason;             ///< Why the example files show a value other than the default; empty when they show the default.
    std::optional<nlohmann::json> exampleValueOnOneGpu; ///< What the example file for a computer with one GPU shows instead, where it differs from the file for two.
    std::string exampleReasonOnOneGpu;     ///< Why the example file for one GPU shows a value other than the default; empty when exampleValueOnOneGpu is unset.

    /// @brief Stores a value the loader has already type-checked.
    std::function<void(SimulationConfig&, const nlohmann::json&)> assign;

    /// @brief Reads the setting back as JSON, by its canonical choice name for a choice.
    std::function<nlohmann::json(const SimulationConfig&)> valueOf;

    /// @return The setting's dotted path, such as "numerics.time_step_size".
    std::string path() const { return section + "." + name; }

    /// @return The option of a choice that `typed` names, whatever the case of its letters; nullptr if the setting has no such option.
    const ChoiceOption* optionNamed(const std::string& typed) const;

    /// @return What the example file written for `machine` shows for this setting.
    nlohmann::json exampleValueFor(ExampleFor machine) const {
        return machine == ExampleFor::OneGpu && exampleValueOnOneGpu ? *exampleValueOnOneGpu : exampleValue;
    }

    /// @return Why the example file written for `machine` shows a value other than the default; empty when it shows the default.
    std::string exampleReasonFor(ExampleFor machine) const {
        return machine == ExampleFor::OneGpu && exampleValueOnOneGpu ? exampleReasonOnOneGpu : exampleReason;
    }
};

/// @brief One section of the JSON file: a named group of settings, possibly holding subsections.
struct SectionInfo {
    std::string path;        ///< Dotted path, such as "gpu.velocity.y".
    std::string title;       ///< Heading.
    std::string description; ///< What the section is for, beyond its title; empty when the title says it.
};

/// @return Every setting, in the order the documentation presents them.
const std::vector<Setting>& allSettings();

/// @return Every section, parents before their subsections, in the order the documentation presents them.
const std::vector<SectionInfo>& allSections();

/// @return The section with this dotted path, or nullptr.
const SectionInfo* findSection(const std::string& path);

/// @return The setting that `key` names in the section with the dotted path `section`, or nullptr.
const Setting* findSetting(const std::string& section, const std::string& key);

/// @return The settings of the section with the dotted path `section`, in the order the documentation presents them; none if the section holds none.
std::vector<const Setting*> settingsInSection(const std::string& section);

/// @return The setting with the dotted path `path`, such as "physics.grashof"; nullptr if there is none.
const Setting* findSettingByPath(const std::string& path);

/// The name of the setting that puts a field on a GPU, which each field of the gpu section has.
constexpr const char* kFieldGpuSettingName = "gpu_index_that_holds_and_solves_this_field";

/**
 * @return The dotted paths of the settings that write or print while a run goes: the files and the messages that a run makes, and the checkpoints. A file that measures the Lyapunov
 *         exponents makes none of them, so the loader switches them off in such a file, and refuses one that switches any of them on. Each is a switch, or is false or a number.
 */
const std::vector<std::string>& settingsAMeasurementDoesNotUse();

/**
 * @param wanted What the person typed.
 * @param candidates Names that exist.
 * @return Up to three candidates that look like `wanted`, best first; empty if none does.
 */
std::vector<std::string> closestNames(const std::string& wanted, const std::vector<std::string>& candidates);

/// @brief A configuration and what the file said to produce it.
struct LoadedConfig {
    SimulationConfig config;                  ///< The configuration, defaults filled in.
    std::set<std::string> settingsGivenByFile; ///< Dotted path of each setting the file gave, in its long name.
    std::string text;                         ///< The text that was read, exactly as it was, comments included; a run keeps a copy of it beside its files.
};

/**
 * @brief Reads, checks and applies a configuration.
 *
 * Comments (// and block) are allowed in the text. Every problem is collected and reported together.
 * @param text The JSON.
 * @param source What to call the text in error messages, such as a file name.
 * @return The configuration.
 * @throws std::runtime_error listing every problem if the text is malformed, has an unknown or misspelt
 *         setting, a value of the wrong type or outside its range, or lacks a required setting.
 */
LoadedConfig loadConfig(const std::string& text, const std::string& source);

/**
 * @brief Reads a configuration from a file; loadConfig() with the file's text.
 * @param path Path to the JSON file.
 * @return The configuration, and which settings the file gave.
 * @throws std::runtime_error if the file cannot be opened, or for the reasons loadConfig() throws.
 */
LoadedConfig loadConfigFile(const std::string& path);

/// @return Every problem the cross-setting rules find in `config`, one sentence each.
std::vector<std::string> crossCheck(const SimulationConfig& config);

/// @return The setting's full documentation, for `--explain`.
std::string renderSettingHelp(const Setting& setting);

/// @return Every setting by section with its summary, for `--list-settings`.
std::string renderSettingList();

/// @return Every setting whose name, Fortran variable or summary contains `word`, in full.
std::string renderSearch(const std::string& word);

/**
 * @param machine The kind of computer the file is for.
 * @return An example file that sets every setting, commented line by line, with the fields placed for `machine` and a title that says which computer it is for;
 * the file loader reads it.
 */
std::string renderExampleConfig(ExampleFor machine);

/**
 * @param machine The kind of computer an example file is for.
 * @return The name the file for that computer is shipped under, in the folder exampleConfigs.
 */
std::string exampleFileName(ExampleFor machine);

/**
 * @return The reference manual of every setting, in Markdown, to sit under a heading of the second level of a larger document: its own headings begin at the third
 * level. It begins with a few lines on how to read an entry and a list of the sections, and then gives every section with its settings.
 */
std::string renderReferenceMarkdown();

/// @return The line of a Markdown document after which the reference manual is generated. The author of the document writes it and the program never changes it.
const std::string& referenceManualMarker();

/**
 * @param document A Markdown document that holds the line `referenceManualMarker()` once, on a line of its own.
 * @return The document up to and including that line, then a blank line and `renderReferenceMarkdown()`, in place of whatever followed the line. What this returns
 * gives itself back when it is given to this function again.
 * @throws std::runtime_error if the document does not hold the line, or holds it more than once.
 */
std::string withTheReferenceManual(const std::string& document);

/**
 * @param loaded A configuration and the settings the file gave.
 * @return Every setting with its value, under the heading of its section.
 */
std::string renderResolvedSettings(const LoadedConfig& loaded);

/**
 * @param config A configuration that loadConfig() has accepted.
 * @param point Which point of the sweep of its constants, counting from 0; 0 for a configuration whose constants are all numbers.
 * @return A copy of the configuration in which each constant that the file gives as a range has the value that it takes at the point, as the constants of a run at that point, and
 * whose sweepPoint is the point, counting from 1.
 * @throws std::out_of_range if `point` is not below the points of the sweep.
 */
SimulationConfig atSweepPoint(const SimulationConfig& config, size_t point);

/// @return `text` wrapped to `width` columns, each line starting with `indent`; blank lines separate paragraphs. A paragraph whose every line begins with four spaces is an example and is kept as it is written.
std::string wrapText(const std::string& text, size_t width, const std::string& indent);

} // namespace config_schema

#endif //CFDSOLVER_SIMULATIONCONFIGSCHEMA_H
