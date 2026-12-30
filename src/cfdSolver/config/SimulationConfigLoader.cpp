/**
 * @file SimulationConfigLoader.cpp
 * @ingroup cfd_solver
 * @brief Reads the JSON file against the table of settings and reports every problem it has.
 */

#include "AxisNames.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>

#include "SimulationConfigSchema.h"
#include "ValueRange.h"
#include "backwardCompatible/OldInitialSettings.h"
#include "backwardCompatible/OldLyapunovAction.h"
#include "backwardCompatible/OldRunSettings.h"
#include "src/cfdSolver/setup/ConvDdd.h"
#include "src/cfdSolver/setup/GridLineFile.h"
#include "src/cfdSolver/setup/StartingFields.h"
#include "PlainText.h"

namespace config_schema {

using nlohmann::json;

namespace {

constexpr double kPi = 3.14159265358979323846;

/// @brief The problems found so far, in the order found.
class Problems {
public:
    /// @brief Records a problem.
    void add(std::string text) { problems_.push_back(std::move(text)); }

    /// @return Whether any problem was found.
    bool any() const { return !problems_.empty(); }

    /// @return All problems as one message about `source`.
    std::string message(const std::string& source) const {
        std::ostringstream text;
        text << source << " has " << problems_.size() << (problems_.size() == 1 ? " problem" : " problems") << ":\n";
        for (size_t i = 0; i < problems_.size(); ++i) text << "  " << (i + 1) << ". " << problems_[i] << "\n";
        text << "Run `cfdSolver --explain <setting name>` for what a setting means, or `cfdSolver --list-settings` for all of them.";
        return text.str();
    }

private:
    std::vector<std::string> problems_;
};

/// @return The value as the file would write it, shortened if it is long.
std::string shown(const json& value) {
    std::string text = value.dump();
    if (text.size() > 48) text = text.substr(0, 45) + "...";
    return text;
}

using plain_text::lowerCase;

/// @return `names` as a quoted, comma-separated list.
std::string quoted(const std::vector<std::string>& names) {
    std::string list;
    for (const std::string& name : names) list += (list.empty() ? "\"" : ", \"") + name + "\"";
    return list;
}

/// @return A sentence tail suggesting `names`, or nothing when there are none.
std::string didYouMean(const std::vector<std::string>& names) {
    return names.empty() ? "" : " Did you mean " + quoted(names) + "?";
}

/// @return The name of a JSON value's type, with an article.
std::string typeName(const json& value) {
    if (value.is_null()) return "null";
    if (value.is_boolean()) return "true or false";
    if (value.is_number()) return "a number";
    if (value.is_string()) return "text";
    if (value.is_array()) return "a list";
    return "a section";
}

/// @brief Follows the events of a JSON parse and notes each key that an object holds twice.
class DuplicateKeyWatcher {
public:
    /// @param problems Where each key that an object holds twice is noted.
    explicit DuplicateKeyWatcher(Problems& problems) : problems_(problems) {}

    /// @brief Takes the next event of the parse.
    /// @param event What happened.
    /// @param parsed The key or object that it happened to.
    void see(json::parse_event_t event, const json& parsed) {
        if (event == json::parse_event_t::object_start) openObject();
        else if (event == json::parse_event_t::object_end) closeObject();
        else if (event == json::parse_event_t::key) seeKey(parsed.get<std::string>());
    }

private:
    /// @brief Opens an object, which is the value of the key that came just before it.
    void openObject() {
        objectKeys_.push_back(pendingKey_);
        keysSeen_.emplace_back();
        pendingKey_.clear();
    }

    /// @brief Closes the object that is open.
    void closeObject() {
        objectKeys_.pop_back();
        keysSeen_.pop_back();
    }

    /// @brief Notes `key` as one of the keys of the open object, and notes it as a problem if that object has it already.
    void seeKey(const std::string& key) {
        if (!keysSeen_.back().insert(key).second)
            problems_.add("\"" + key + "\" appears twice in " + pathOfOpenObject() + "; the second would silently replace the first, so remove one.");
        pendingKey_ = key;
    }

    /// @return The dotted path of the open object, or "the top level" if it is the file's own.
    std::string pathOfOpenObject() const {
        std::string path;
        for (const std::string& key : objectKeys_) path += (path.empty() || key.empty() ? "" : ".") + key;
        return path.empty() ? std::string("the top level") : path;
    }

    Problems& problems_;
    std::vector<std::string> objectKeys_;          ///< The key that each open object is the value of, the outermost first.
    std::vector<std::set<std::string>> keysSeen_;  ///< The keys that each open object has had so far, the outermost first.
    std::string pendingKey_;                       ///< The latest key, which names the object that opens next, if one does.
};

/// @brief Reads the text and notes each key that an object holds twice.
json parseText(const std::string& text, const std::string& source, Problems& problems) {
    DuplicateKeyWatcher watcher(problems);
    const auto callback = [&watcher](int, json::parse_event_t event, json& parsed) {
        watcher.see(event, parsed);
        return true;
    };
    try {
        return json::parse(text, callback, true, true);
    } catch (const json::parse_error& error) {
        throw std::runtime_error("Malformed JSON in " + source + ": " + error.what());
    }
}

/// @brief One value found in the file, tied to the setting it is for.
struct Found {
    const Setting* setting;
    const json* value;
};

/// @brief What walking the file found.
struct Walk {
    std::vector<Found> found;
    std::set<std::string> sectionsPresent; ///< Paths of the sections the file has.
};

/// @return The path of every section.
std::vector<std::string> everySectionPath() {
    std::vector<std::string> paths;
    for (const SectionInfo& section : allSections()) paths.push_back(section.path);
    return paths;
}

/// @return The names of the settings of the section `path`.
std::vector<std::string> everyNameIn(const std::string& path) {
    std::vector<std::string> names;
    for (const Setting* setting : settingsInSection(path)) names.push_back(setting->name);
    return names;
}

/// @return The settings, in any section, that are named `key`.
std::vector<const Setting*> settingsNamed(const std::string& key) {
    std::vector<const Setting*> named;
    for (const Setting& setting : allSettings())
        if (setting.name == key) named.push_back(&setting);
    return named;
}

/// @brief Notes an entry at the top level of the file that is not a section, and says where a setting of that name belongs.
void noteTopLevelSetting(const std::string& key, Problems& problems) {
    const std::vector<const Setting*> homes = settingsNamed(key);
    std::string hint = homes.empty() ? "" : " \"" + key + "\" is a setting of the \"" + homes.front()->section + "\" section.";
    problems.add("\"" + key + "\" sits at the top level of the file, where only sections belong." + hint +
                 " A note to yourself is fine if its name starts with an underscore.");
}

/// @brief A setting that an earlier version had and that was removed because another setting says the same, with what a file that gives it should give instead.
struct RetiredSetting {
    const char* path;    ///< The section and the name, as a file gave them.
    const char* instead; ///< What to give in its place.
};

/// The settings that were removed, which a file written for an earlier version may still give.
const RetiredSetting kRetiredSettings[] = {
    {"lyapunov_exponents.number_of_intervals", "A measurement takes the intervals that numerics.total_time holds: give numerics.total_time as the number of intervals times "
                                               "lyapunov_exponents.time_steps_per_interval times numerics.time_step_size."},
    {"lyapunov_exponents.stop_early_when_the_estimates_differ_by_less_than", "A measurement reads numerics.stop_early_when_largest_residual_is_below in its place: give the "
                                                                              "number there."}};

/// @return What to give in place of the setting `path`, if a version took it away; otherwise an empty string.
std::string whatTookThePlaceOf(const std::string& path) {
    for (const RetiredSetting& retired : kRetiredSettings)
        if (path == retired.path) return retired.instead;
    return "";
}

/// @brief Notes an entry of the section `path` that no setting of that section is named, and says which setting is meant, where it is one that an earlier version had and none has now.
void noteUnknownSetting(const std::string& path, const std::string& key, Problems& problems) {
    std::string hint = didYouMean(closestNames(key, everyNameIn(path)));
    const std::vector<const Setting*> homes = settingsNamed(key);
    if (!homes.empty()) hint += " A setting by that name belongs in the \"" + homes.front()->section + "\" section.";
    const std::string instead = whatTookThePlaceOf(path + "." + key);
    if (instead.empty()) problems.add("\"" + path + "." + key + "\" is not a setting the program knows." + hint);
    else problems.add("\"" + path + "." + key + "\" is no longer a setting. " + instead);
}

void walk(const json& object, const std::string& path, Walk& result, Problems& problems);

/// @brief Walks the object `value`, which the file gives as the section `path`; notes it if the program has no such section.
void walkSection(const std::string& path, const json& value, Walk& result, Problems& problems) {
    const SectionInfo* section = findSection(path);
    if (!section) {
        problems.add("\"" + path + "\" is not a section the program knows." + didYouMean(closestNames(path, everySectionPath())) + " Its contents were not checked.");
        return;
    }
    result.sectionsPresent.insert(section->path);
    walk(value, path, result, problems);
}

/**
 * @brief Places one entry of the file: as a section to walk, as a setting found, or as a problem.
 *
 * An entry whose value is an object is a section, unless its name is that of a setting of the section it sits in: then it is a
 * setting given a value of the wrong type, and apply() says so, rather than the entry being called an unknown section.
 */
void walkEntry(const std::string& key, const json& value, const std::string& path, Walk& result, Problems& problems) {
    const bool namesASetting = !path.empty() && findSetting(path, key) != nullptr;
    if (value.is_object() && !namesASetting) walkSection(path.empty() ? key : path + "." + key, value, result, problems);
    else if (path.empty()) noteTopLevelSetting(key, problems);
    else if (const Setting* setting = findSetting(path, key)) result.found.push_back({setting, &value});
    else noteUnknownSetting(path, key, problems);
}

/// @brief Walks one object of the file, collecting the settings it holds and noting what it cannot place. An entry whose name starts with an underscore is a note to the reader and is skipped.
void walk(const json& object, const std::string& path, Walk& result, Problems& problems) {
    for (const auto& item : object.items())
        if (item.key().empty() || item.key()[0] != '_') walkEntry(item.key(), item.value(), path, result, problems);
}

/// @brief Stores the value of `found`; notes the reason if its setting refuses it, as a starting value does a text that is written as a random start and is not a good one.
void assignNotingRefusal(const Found& found, SimulationConfig& config, Problems& problems) {
    try {
        found.setting->assign(config, *found.value);
    } catch (const std::invalid_argument& error) {
        problems.add(found.setting->path() + ": " + error.what());
    }
}

/// @brief Stores the number, file name or random start that `found` gives a starting value; notes the problem if it is none of them, or is a random start that is not a good one.
void applyStartingValue(const Found& found, SimulationConfig& config, Problems& problems) {
    const json& value = *found.value;
    if (value.is_number() || value.is_string()) assignNotingRefusal(found, config, problems);
    else problems.add(found.setting->path() + " must be a number, the name of a text file in quotes, or uniform(low, high) or gaussian(mean, standard_deviation) in quotes, "
                      "but the file gives " + shown(value) + " (" + typeName(value) + ").");
}

/// @return Whether `number` lies outside the range of `setting`, which is noted as a problem of what `label` names.
bool outsideRange(const Setting& setting, const std::string& label, double number, Problems& problems) {
    if (setting.range.contains(number)) return false;
    problems.add(plain_text::textOf(label, " must be ", setting.range.describe(), ", but the file gives ", number, "."));
    return true;
}

/// @return Whether `value` is a number with no fraction, however the file writes it.
bool isWhole(const json& value) {
    return value.is_number_integer() || (value.is_number_float() && std::isfinite(value.get<double>()) && value.get<double>() == std::floor(value.get<double>()));
}

/// @return Whether the whole number `number` is too large or too small for an int.
bool doesNotFitAnInt(double number) {
    return number < (double)std::numeric_limits<int>::min() || number > (double)std::numeric_limits<int>::max();
}

/// @return The whole number that `value` is, if it is one, fits an int and lies in the range of `setting`; otherwise nothing, and the problem is noted as one of what `label` names.
std::optional<int> wholeNumberOf(const json& value, const std::string& label, const Setting& setting, Problems& problems) {
    if (!isWhole(value)) problems.add(label + " must be a whole number, but the file gives " + shown(value) + " (" + typeName(value) + ").");
    else if (doesNotFitAnInt(value.get<double>())) problems.add(label + " is too large to be a whole-number setting: " + shown(value) + ".");
    else if (!outsideRange(setting, label, value.get<double>(), problems)) return (int)value.get<double>();
    return std::nullopt;
}

/// @return The entries of the list `value` of `setting`, if each is a whole number in its range; otherwise nothing, and the problem with each entry that is not is noted.
std::optional<json> wholeNumbersOf(const json& value, const Setting& setting, Problems& problems) {
    json numbers = json::array();
    for (size_t at = 0; at < value.size(); ++at)
        if (const std::optional<int> number = wholeNumberOf(value[at], setting.path() + ", entry " + std::to_string(at + 1) + ",", setting, problems)) numbers.push_back(*number);
    return numbers.size() == value.size() ? std::optional<json>(numbers) : std::nullopt;
}

/// @brief Stores the list of whole numbers that `value` is, in the setting; notes the problem if it is no list, is empty, or holds an entry that is no whole number in the setting's range.
void applyWholeNumberList(const json& value, const Setting& setting, SimulationConfig& config, Problems& problems) {
    if (!value.is_array() || value.empty())
        problems.add(setting.path() + " must be a list of whole numbers such as [0, 1], with at least one, but the file gives " + shown(value) + " (" + typeName(value) + ").");
    else if (const std::optional<json> numbers = wholeNumbersOf(value, setting, problems)) setting.assign(config, *numbers);
}

/// @brief Notes that the value of `found` is neither a number nor a range, which its setting takes: what the file gives, and how a range is written.
void noteNeitherNumberNorRange(const Found& found, Problems& problems) {
    problems.add(found.setting->path() + " must be a number, but the file gives " + shown(*found.value) + " (" + typeName(*found.value) + "). A range, to run at many values, is written \"range(start, stop, step)\" in quotes.");
}

/// @return The range that the text of `found` is; nothing if the text is not written as a range, which is noted.
/// @throws std::invalid_argument if the text is written as a range, but is not a good one.
std::optional<ValueRange> parsedRangeNotingNone(const Found& found, Problems& problems) {
    const std::optional<ValueRange> range = ValueRange::parse(found.value->get<std::string>());
    if (!range) noteNeitherNumberNorRange(found, problems);
    return range;
}

/// @brief Notes that the text of `found` is a range that is refused, for the reason `why`.
/// @return Nothing, for the caller to return as the range.
std::optional<ValueRange> noteRefusedRange(const Found& found, const char* why, Problems& problems) {
    problems.add(found.setting->path() + ": " + why);
    return std::nullopt;
}

/// @return The range that the text of `found` is, if it is a good one; otherwise nothing, and the problem is noted.
std::optional<ValueRange> rangeNotingRefusal(const Found& found, Problems& problems) {
    try {
        return parsedRangeNotingNone(found, problems);
    } catch (const std::invalid_argument& error) {
        return noteRefusedRange(found, error.what(), problems);
    }
}

/// @return Whether `number`, which is the first or the last number of `range` as `which` says, lies in the range of `setting`; if not, the problem is noted.
bool endOfRangeIsAllowed(const Setting& setting, const ValueRange& range, const std::string& which, double number, Problems& problems) {
    return !outsideRange(setting, setting.path() + ", the " + which + " number of " + range.text() + ",", number, problems);
}

/// @return Whether the first and the last number of `range` lie in the range of `setting`; if not, the problem with each is noted. The numbers between lie there too, since the allowed numbers are one stretch.
bool endsOfRangeAreAllowed(const Setting& setting, const ValueRange& range, Problems& problems) {
    const bool firstFits = endOfRangeIsAllowed(setting, range, "first", range.first(), problems);
    const bool lastFits = endOfRangeIsAllowed(setting, range, "last", range.at(range.size() - 1), problems);
    return firstFits && lastFits;
}

/// @brief Stores the one number that `found` gives; the constant is not looped over.
void applyOneNumber(const Found& found, SimulationConfig& config, Problems& problems) {
    if (outsideRange(*found.setting, found.setting->path(), found.value->get<double>(), problems)) return;
    config.sweep.clear(found.setting->path());
    found.setting->assign(config, *found.value);
}

/// @brief Stores the range that the text of `found` is: the constant is looped over its numbers, and its value is the first of them until a run is made at a point.
void applyRange(const Found& found, SimulationConfig& config, Problems& problems) {
    const std::optional<ValueRange> range = rangeNotingRefusal(found, problems);
    if (!range || !endsOfRangeAreAllowed(*found.setting, *range, problems)) return;
    config.sweep.set(found.setting->path(), *range);
    found.setting->assign(config, json(range->first()));
}

/// @brief Stores the number, or the range of numbers, that `found` gives a constant of the physics; notes the problem if it is neither, or lies outside what the setting allows.
void applyNumberOrRange(const Found& found, SimulationConfig& config, Problems& problems) {
    const json& value = *found.value;
    if (value.is_number()) applyOneNumber(found, config, problems);
    else if (value.is_string()) applyRange(found, config, problems);
    else noteNeitherNumberNorRange(found, problems);
}

/// @brief Stores the null that `found` gives if its setting takes null for "not set", and otherwise notes that it does not.
void applyNull(const Found& found, SimulationConfig& config, Problems& problems) {
    if (found.setting->mayBeNull) found.setting->assign(config, *found.value);
    else problems.add(found.setting->path() + " is null, which this setting does not accept; give it a value.");
}

/// @brief Stores the whole number that `found` gives; notes the problem if it is no whole number, or lies outside what the setting allows.
void applyWholeNumber(const Found& found, SimulationConfig& config, Problems& problems) {
    const Setting& setting = *found.setting;
    if (const std::optional<int> number = wholeNumberOf(*found.value, setting.path(), setting, problems)) setting.assign(config, json(*number));
}

/// @brief Stores the number that `found` gives; notes the problem if it is no number, or lies outside what the setting allows.
void applyRealNumber(const Found& found, SimulationConfig& config, Problems& problems) {
    const json& value = *found.value;
    const Setting& setting = *found.setting;
    if (!value.is_number()) problems.add(setting.path() + " must be a number, but the file gives " + shown(value) + " (" + typeName(value) + ").");
    else if (!outsideRange(setting, setting.path(), value.get<double>(), problems)) setting.assign(config, value);
}

/// @brief Stores the true or false that `found` gives; notes the problem if it is neither.
void applySwitch(const Found& found, SimulationConfig& config, Problems& problems) {
    if (found.value->is_boolean()) found.setting->assign(config, *found.value);
    else problems.add(found.setting->path() + " must be true or false (written without quotes, and not 0 or 1), but the file gives " + shown(*found.value) + ".");
}

/// @brief Stores the text that `found` gives; notes the problem if it is no text.
void applyText(const Found& found, SimulationConfig& config, Problems& problems) {
    if (found.value->is_string()) found.setting->assign(config, *found.value);
    else problems.add(found.setting->path() + " must be text in quotes, but the file gives " + shown(*found.value) + " (" + typeName(*found.value) + ").");
}

/// @return The position of the first entry of the list `list` that is no number, if there is one.
std::optional<size_t> firstEntryThatIsNoNumber(const json& list) {
    for (size_t position = 0; position < list.size(); ++position)
        if (!list[position].is_number()) return position;
    return std::nullopt;
}

/// @brief Stores the list of numbers that `found` gives; notes the problem if it is no list, or holds an entry that is no number.
void applyRealNumberList(const Found& found, SimulationConfig& config, Problems& problems) {
    const json& value = *found.value;
    const std::string label = found.setting->path();
    if (!value.is_array()) problems.add(label + " must be a list of numbers such as [1.5, 2.5], but the file gives " + shown(value) + " (" + typeName(value) + ").");
    else if (const std::optional<size_t> bad = firstEntryThatIsNoNumber(value)) problems.add(label + " must hold only numbers, but entry " + std::to_string(*bad + 1) + " is " + shown(value[*bad]) + ".");
    else found.setting->assign(config, value);
}

/// @return The name of each option of the choice `setting`, in the order of the table.
std::vector<std::string> optionNamesOf(const Setting& setting) {
    std::vector<std::string> names;
    for (const ChoiceOption& option : setting.choices) names.push_back(option.name);
    return names;
}

/// @return The sentence that says which options of `setting` may be followed by a number of runs in brackets, and how; nothing if none may.
std::string runCountHint(const Setting& setting) {
    std::vector<std::string> counted;
    for (const ChoiceOption& option : setting.choices)
        if (option.takesARunCount) counted.push_back(option.name);
    if (counted.empty()) return "";
    return " " + plain_text::listedWithAnd(counted) + " may be followed by a number of runs in brackets, as in " + counted.front() + "(8).";
}

/// @brief Stores the option, and the number of runs in brackets after it, that `typed` gives; notes the problem if the option takes no number, or the number is no good.
void applyOptionWithRunCount(const Setting& setting, const ChoiceOption& option, const std::string& typed, SimulationConfig& config, Problems& problems) {
    try {
        setting.assign(config, json(option.name + "(" + std::to_string(runCountOf(typed)) + ")"));
    } catch (const std::invalid_argument& error) {
        problems.add(setting.path() + " = \"" + typed + "\": " + error.what() + ".");
    }
}

/// @brief Stores the option that the text `typed` names, with the number of runs that it may carry in brackets, however the letters are cased; notes the problem, with the names it is close to, if it names none.
void applyChoiceNamed(const Setting& setting, const std::string& typed, SimulationConfig& config, Problems& problems) {
    const std::string name = nameBeforeTheBrackets(typed);
    const ChoiceOption* option = setting.optionNamed(name);
    const std::vector<std::string> names = optionNamesOf(setting);
    if (!option) problems.add(setting.path() + " = \"" + typed + "\" is not valid; it must be one of " + quoted(names) + "." + runCountHint(setting) + didYouMean(closestNames(name, names)));
    else if (typed.find('(') == std::string::npos) setting.assign(config, json(option->name));
    else if (!option->takesARunCount) problems.add(setting.path() + " = \"" + typed + "\": \"" + option->name + "\" takes no number of runs." + runCountHint(setting));
    else applyOptionWithRunCount(setting, *option, typed, config, problems);
}

/// @return What a setting that is false or a number takes, in words: "false, or a whole number that is at least 1".
std::string falseOrNumberWords(const Setting& setting) {
    const std::string range = setting.range.describe();
    return std::string("false, or ") + (setting.kind == ValueKind::WholeNumberOrOff ? "a whole number" : "a number") + (range.empty() ? "" : " that is " + range);
}

/// @return Whether the number of `found` is one that its setting takes; if not, the problem is noted, in the words that a setting that takes a number alone uses.
bool isANumberTheSettingTakes(const Found& found, Problems& problems) {
    const Setting& setting = *found.setting;
    if (setting.kind == ValueKind::WholeNumberOrOff) return wholeNumberOf(*found.value, setting.path(), setting, problems).has_value();
    return !outsideRange(setting, setting.path(), found.value->get<double>(), problems);
}

/// @brief Stores the false or the number that `found` gives, 0 being false; notes the problem if it is true, or no number, or a number that the setting does not take.
void applyFalseOrNumber(const Found& found, SimulationConfig& config, Problems& problems) {
    const json& value = *found.value;
    if (readsAsFalse(value)) found.setting->assign(config, json(false));
    else if (value.is_number() && isANumberTheSettingTakes(found, problems)) found.setting->assign(config, value);
    else if (!value.is_number())
        problems.add(found.setting->path() + " must be " + falseOrNumberWords(*found.setting) + ", but the file gives " + shown(value) + (value.is_boolean() ? "" : " (" + typeName(value) + ")") + ".");
}

/// @brief Stores the option that `found` names; notes the problem if it is no text, or names no option.
void applyChoice(const Found& found, SimulationConfig& config, Problems& problems) {
    const Setting& setting = *found.setting;
    if (found.value->is_string()) applyChoiceNamed(setting, found.value->get<std::string>(), config, problems);
    else problems.add(setting.path() + " must be one of " + quoted(optionNamesOf(setting)) + " (in quotes), but the file gives " + shown(*found.value) + ".");
}

/// @brief Checks one value against its setting and stores it; notes the problem if it does not fit.
void apply(const Found& found, SimulationConfig& config, Problems& problems) {
    if (found.value->is_null()) {
        applyNull(found, config, problems);
        return;
    }
    switch (found.setting->kind) {
        case ValueKind::WholeNumber: applyWholeNumber(found, config, problems); break;
        case ValueKind::WholeNumberList: applyWholeNumberList(*found.value, *found.setting, config, problems); break;
        case ValueKind::RealNumber: applyRealNumber(found, config, problems); break;
        case ValueKind::WholeNumberOrOff:
        case ValueKind::RealNumberOrOff: applyFalseOrNumber(found, config, problems); break;
        case ValueKind::Switch: applySwitch(found, config, problems); break;
        case ValueKind::Text: applyText(found, config, problems); break;
        case ValueKind::StartingValue: applyStartingValue(found, config, problems); break;
        case ValueKind::NumberOrRange: applyNumberOrRange(found, config, problems); break;
        case ValueKind::RealNumberList: applyRealNumberList(found, config, problems); break;
        case ValueKind::Choice: applyChoice(found, config, problems); break;
    }
}

/// @return The required settings that the file does not give, by the path of their section.
std::map<std::string, std::vector<const Setting*>> missingRequiredBySection(const std::set<const Setting*>& given) {
    std::map<std::string, std::vector<const Setting*>> missingBySection;
    for (const Setting& setting : allSettings())
        if (setting.isRequired && !given.count(&setting)) missingBySection[setting.section].push_back(&setting);
    return missingBySection;
}

/// @return The names of `settings`, separated by commas.
std::string namesSeparatedByCommas(const std::vector<const Setting*>& settings) {
    std::vector<std::string> names;
    for (const Setting* setting : settings) names.push_back(setting->name);
    return plain_text::commaSeparated(names);
}

/// @brief Notes the settings of the section `section` that the file lacks: one problem if the file has no such section, and otherwise one for each.
void noteMissingInSection(const SectionInfo& section, const std::vector<const Setting*>& missing, bool fileHasTheSection, Problems& problems) {
    if (!fileHasTheSection) problems.add("config is missing the required \"" + section.path + "\" section, which must give: " + namesSeparatedByCommas(missing) + ".");
    else for (const Setting* setting : missing) problems.add(setting->path() + " is required but missing from the config file.");
}

/// @brief Notes each required setting the file lacks. A whole missing section is one problem.
void checkRequired(const Walk& walked, const std::set<const Setting*>& given, Problems& problems) {
    const auto missingBySection = missingRequiredBySection(given);
    for (const SectionInfo& section : allSections()) {
        const auto missing = missingBySection.find(section.path);
        if (missing != missingBySection.end()) noteMissingInSection(section, missing->second, walked.sectionsPresent.count(section.path) > 0, problems);
    }
}

/// @return The settings the file gives; notes each that it gives twice, which a key written with dots at the top level can do.
std::set<const Setting*> settingsGiven(const Walk& walked, Problems& problems) {
    std::set<const Setting*> given;
    for (const Found& found : walked.found)
        if (!given.insert(found.setting).second) problems.add(found.setting->path() + " is given twice.");
    return given;
}

/// @brief Checks and stores every value the file gave, setting by setting in the order of the table, and notes which settings the file gave.
void applyInTableOrder(const Walk& walked, LoadedConfig& loaded, Problems& problems) {
    for (const Setting& setting : allSettings()) {
        for (const Found& found : walked.found) {
            if (found.setting != &setting) continue;
            apply(found, loaded.config, problems);
            loaded.settingsGivenByFile.insert(setting.path());
        }
    }
}

/// @return The settings of the lyapunov_exponents section that ask for a measurement, which may be null, that `config` gives as null, if `nullOnes`, and the ones that it gives otherwise, each as a path.
std::vector<std::string> lyapunovSettingsGiven(const SimulationConfig& config, bool nullOnes) {
    std::vector<std::string> paths;
    for (const Setting& setting : allSettings())
        if (setting.section == "lyapunov_exponents" && setting.mayBeNull && setting.valueOf(config).is_null() == nullOnes) paths.push_back(setting.path());
    return paths;
}

/// What a problem with measuring the Lyapunov exponents begins with: the file gives the settings that ask for it, which the measurement answers with what it needs.
const std::string kAskingToMeasure = "The file gives the settings of lyapunov_exponents that ask for a measurement, so it measures the Lyapunov exponents, which ";

/// @return What is wrong with a file that gives some of the settings of lyapunov_exponents and not all of them; or nothing.
std::vector<std::string> partlyGivenLyapunovProblems(const SimulationConfig& config) {
    if (!config.lyapunov.isAsked() || config.lyapunov.isComplete()) return {};
    return {"The file gives " + plain_text::commaSeparated(lyapunovSettingsGiven(config, false)) + " of the lyapunov_exponents settings but null for " +
            plain_text::commaSeparated(lyapunovSettingsGiven(config, true)) + ". A measurement of the Lyapunov exponents needs every one of them, and a file that gives none of them measures nothing."};
}

/// @return What is wrong with the GPUs of `config`, which gives the settings that ask to measure the exponents: fields on more than one, where the file does not list the GPUs to use, which puts every field of a solver on its GPU; or nothing.
std::vector<std::string> severalGpuProblems(const SimulationConfig& config) {
    if (!config.measuresLyapunovExponents() || config.lyapunov.gpuOfEachEngine || config.gpuOfEachRunAtTheSameTime || config.fieldDevices().size() < 2) return {};
    return {kAskingToMeasure + "needs every field on one GPU, but the gpu settings put them on GPUs " + plain_text::commaSeparated(plain_text::numbersAsText(config.fieldDevices())) +
            ". Give each " + kFieldGpuSettingName + " the same value. Or give " + kUseGpusSetting + ", which puts a complete solver on each GPU that it lists."};
}

/// @return What is wrong with a file that lists the GPUs to use and asks for one run that is not a measurement of the Lyapunov exponents, which the list does nothing for; or nothing.
std::vector<std::string> useGpusForOneRunProblems(const SimulationConfig& config) {
    if (!config.gpuOfEachRunAtTheSameTime || config.totalRuns() != 1 || config.lyapunov.isAsked()) return {};
    return {std::string("The file gives ") + kUseGpusSetting + ", which makes several runs at the same time, one on each GPU, or shares one measurement of the Lyapunov exponents between GPUs, "
            "but it asks for one run that does not measure the exponents. Ask for several runs, as in run(8), or give the settings of lyapunov_exponents, or set " + kUseGpusSetting + " to null."};
}

/// @return The problem of a list of `engines` engines for a measurement of `exponents` exponents, which follows one path more than that.
std::string tooManyEnginesMessage(size_t engines, size_t exponents) {
    const std::string paths = std::to_string(exponents + 1);
    return std::string(kUseGpusSetting) + " lists " + std::to_string(engines) + " GPUs for the engines of the measurement, but a measurement of " + std::to_string(exponents) + " exponents has " + paths +
           " paths (the flow, and a perturbed copy of it for each exponent), and an engine that takes no path does nothing and holds a solver's memory. List at most " + paths +
           " GPUs, or ask for more exponents.";
}

/// @return What is wrong with a list of engines that is longer than the paths of the measurement it is given: an engine without a path does nothing and holds a solver; or nothing.
std::vector<std::string> moreEnginesThanPathsProblems(const SimulationConfig& config) {
    if (!config.measuresLyapunovExponents() || !config.lyapunov.gpuOfEachEngine) return {};
    if (config.lyapunov.engines() <= (size_t)*config.lyapunov.numExponents + 1) return {};
    return {tooManyEnginesMessage(config.lyapunov.engines(), (size_t)*config.lyapunov.numExponents)};
}

/// The setting that has a measurement of the Lyapunov exponents write its progress.
constexpr const char* kLyapunovProgressSetting = "output.write_lyapunov_progress_every_this_many_intervals";

/// @return What is wrong with a file that has the progress of a measurement written and gives no settings of lyapunov_exponents, so that it makes no measurement; or nothing.
std::vector<std::string> progressWithoutAMeasurementProblems(const SimulationConfig& config) {
    if (config.lyapunovProgressEvery <= 0 || config.measuresLyapunovExponents()) return {};
    return {std::string(kLyapunovProgressSetting) + " is " + std::to_string(config.lyapunovProgressEvery) + ", but the file does not give the settings of lyapunov_exponents, so it makes no "
            "measurement and has no progress to write. Set it to false, or give the settings of lyapunov_exponents."};
}

/// The setting that has the warm-up of a measurement take its first steps in single precision.
constexpr const char* kSinglePrecisionWarmUpSetting = "lyapunov_exponents.warm_up_time_steps_taken_in_single_precision";

/// @return What is wrong with a file that has warm-up steps taken in single precision and gives no settings of lyapunov_exponents, so that it makes no measurement and has no warm-up; or nothing.
std::vector<std::string> singlePrecisionWarmUpWithoutAMeasurementProblems(const SimulationConfig& config) {
    if (config.measuresLyapunovExponents()) return {};
    return {std::string(kSinglePrecisionWarmUpSetting) + " is " + std::to_string(config.lyapunov.singlePrecisionWarmupSteps) + ", but the file does not give the settings of lyapunov_exponents, "
            "so it makes no measurement and has no warm-up to take. Set it to false, or give the settings of lyapunov_exponents."};
}

/// @return What is wrong with a file that has warm-up steps taken in single precision for a run that is in single precision already; or nothing.
std::vector<std::string> singlePrecisionWarmUpInSinglePrecisionProblems(const SimulationConfig& config) {
    if (config.precision != Precision::Single) return {};
    return {std::string(kSinglePrecisionWarmUpSetting) + " is " + std::to_string(config.lyapunov.singlePrecisionWarmupSteps) + ", but numerics.floating_point_precision is single, so every step is "
            "taken in single precision already. Set it to false, or set numerics.floating_point_precision to double."};
}

/// @return What is wrong with a file that has more warm-up steps taken in single precision than the warm-up has; or nothing.
std::vector<std::string> singlePrecisionWarmUpLongerThanTheWarmUpProblems(const SimulationConfig& config) {
    if (!config.lyapunov.warmupSteps || config.lyapunov.singlePrecisionWarmupSteps <= *config.lyapunov.warmupSteps) return {};
    return {std::string(kSinglePrecisionWarmUpSetting) + " is " + std::to_string(config.lyapunov.singlePrecisionWarmupSteps) + ", but lyapunov_exponents.warm_up_time_steps_before_measuring is " +
            std::to_string(*config.lyapunov.warmupSteps) + ", and the steps in single precision are some of those. Give at most " + std::to_string(*config.lyapunov.warmupSteps) + "."};
}

/// @return What is wrong with a file that has warm-up steps taken in single precision: no measurement to have a warm-up, a run in single precision already, or more steps than the warm-up has; or nothing where it has none.
std::vector<std::string> singlePrecisionWarmUpProblems(const SimulationConfig& config) {
    if (config.lyapunov.singlePrecisionWarmupSteps <= 0) return {};
    return plain_text::concatenated({singlePrecisionWarmUpWithoutAMeasurementProblems(config), singlePrecisionWarmUpInSinglePrecisionProblems(config),
                                     singlePrecisionWarmUpLongerThanTheWarmUpProblems(config)});
}

/// The three settings that end a measurement early, which a file gives together or not at all, as the messages that name them write them: how little the latest estimates may differ by, which is the
/// residual setting of a run, and the two that say how estimates are kept and compared.
constexpr const char* kSettleToleranceSetting = "numerics.stop_early_when_largest_residual_is_below";
constexpr const char* kSettleEverySetting = "lyapunov_exponents.compare_estimates_every_this_many_intervals";
constexpr const char* kSettleComparedSetting = "lyapunov_exponents.number_of_estimates_compared";

/// @return The paths of the two settings that say how estimates are compared which `config` gives, if `given`, and the paths of those that it leaves false otherwise.
std::vector<std::string> howToCompareSettings(const SimulationConfig& config, bool given) {
    std::vector<std::string> paths;
    if ((config.lyapunov.settleEveryIntervals > 0) == given) paths.push_back(kSettleEverySetting);
    if ((config.lyapunov.settleEstimatesCompared > 0) == given) paths.push_back(kSettleComparedSetting);
    return paths;
}

/// @return The paths of the three settings that end a measurement early which `config` gives, if `given`, and the paths of those that it leaves false otherwise.
std::vector<std::string> settlingSettings(const SimulationConfig& config, bool given) {
    std::vector<std::string> paths;
    if ((config.epsConvergence > 0.0) == given) paths.push_back(kSettleToleranceSetting);
    for (const std::string& path : howToCompareSettings(config, given)) paths.push_back(path);
    return paths;
}

/// @return What is wrong with a file that measures the Lyapunov exponents and gives some of the three settings that end it early and not all of them; or nothing.
std::vector<std::string> partlyGivenSettlingProblems(const SimulationConfig& config) {
    const size_t given = settlingSettings(config, true).size();
    if (!config.measuresLyapunovExponents() || given == 0 || given == 3) return {};
    return {"The file gives " + plain_text::listedWithAnd(settlingSettings(config, true)) + " but not " + plain_text::listedWithAnd(settlingSettings(config, false)) + ". A measurement compares its "
            "estimates, and ends once they have settled, only if the file gives all three of " + kSettleToleranceSetting + ", " + kSettleEverySetting + " and " + kSettleComparedSetting +
            ", and takes every interval if it gives none of them: give the others, or set these to false."};
}

/// @return What is wrong with a file that gives the settings that say how estimates are compared and no settings of lyapunov_exponents, so that it makes no measurement and has no estimates to compare; or nothing.
std::vector<std::string> settlingWithoutAMeasurementProblems(const SimulationConfig& config) {
    if (!config.lyapunov.givesSomeOfHowToCompare() || config.measuresLyapunovExponents()) return {};
    return {"The file gives " + plain_text::listedWithAnd(howToCompareSettings(config, true)) + ", but it does not give the settings of lyapunov_exponents, so it makes no measurement and has no "
            "estimates to compare. Set them to false, or give the settings of lyapunov_exponents."};
}

/// @return What is wrong with a file that measures the Lyapunov exponents and gives a total time that is not a whole number of intervals, or holds none; or nothing.
std::vector<std::string> totalTimeOfTheMeasurementProblems(const SimulationConfig& config) {
    const std::string problem = config.totalTimeProblem();
    if (!config.measuresLyapunovExponents() || problem.empty()) return {};
    return {problem};
}

/// @return What is wrong with a file whose settings that compare estimates ask for more intervals before every estimate is there than the measurement has, so that it could never end early; or nothing.
std::vector<std::string> settlingThatCannotEndTheMeasurementProblems(const SimulationConfig& config) {
    if (!config.measuresLyapunovExponents() || !config.comparesEstimates() || !config.totalTimeProblem().empty()) return {};
    const long long needed = static_cast<long long>(config.lyapunov.settleEveryIntervals) * config.lyapunov.settleEstimatesCompared;
    const long long intervals = static_cast<long long>(config.lyapunovIntervals());
    if (needed <= intervals) return {};
    return {plain_text::textOf(kSettleEverySetting, " is ", config.lyapunov.settleEveryIntervals, " and ", kSettleComparedSetting, " is ", config.lyapunov.settleEstimatesCompared,
                               ", so the estimates are all there only after ", needed, " intervals, but numerics.total_time, ", plain_text::numberText(config.runDuration), ", holds only ", intervals,
                               " of ", plain_text::numberText(config.lyapunovIntervalTime(), 10), " each, so the measurement could never end early. Give numerics.total_time at least ",
                               plain_text::numberText(static_cast<double>(needed) * config.lyapunovIntervalTime(), 10), ", or compare fewer estimates, or keep them closer.")};
}

/// @return What is wrong with a file that gives the settings that end a measurement early, or a total time for a measurement: some of them and not all, no measurement to compare the estimates of, a total time that is not
/// a whole number of intervals, or more intervals to wait for than the measurement has; or nothing where it gives none.
std::vector<std::string> settlingProblems(const SimulationConfig& config) {
    return plain_text::concatenated({partlyGivenSettlingProblems(config), settlingWithoutAMeasurementProblems(config), totalTimeOfTheMeasurementProblems(config),
                                     settlingThatCannotEndTheMeasurementProblems(config)});
}

/// @return What is wrong with the Lyapunov settings and the GPUs to use of `config`: some Lyapunov settings given and not all, fields on more than one GPU where all are given, GPUs to use for one run that is no measurement, a list of engines that does not fit the measurement, warm-up steps in single precision that do not fit it, settings that compare estimates that do not fit it, and the progress of a measurement that the file does not make. Nothing is wrong with a file that gives none.
std::vector<std::string> lyapunovProblems(const SimulationConfig& config) {
    return plain_text::concatenated({partlyGivenLyapunovProblems(config), severalGpuProblems(config), useGpusForOneRunProblems(config), moreEnginesThanPathsProblems(config),
                                     progressWithoutAMeasurementProblems(config), singlePrecisionWarmUpProblems(config), settlingProblems(config)});
}

/// @return What is wrong with a file that says "measure_lyapunov_exponents", which earlier versions took for a measurement, and gives no setting of lyapunov_exponents; or nothing.
std::vector<std::string> earlierActionWithoutSettingsProblems(const SimulationConfig& config, bool saidTheEarlierValue) {
    if (!saidTheEarlierValue || config.lyapunov.isAsked()) return {};
    return {"program.what_to_do_with_this_file is \"measure_lyapunov_exponents\", which needs every setting of the lyapunov_exponents section, but the file gives null for " +
            plain_text::commaSeparated(lyapunovSettingsGiven(config, true)) + "."};
}

/// The setting of the Hartmann number, which the scale of gravity may be divided by.
constexpr const char* kHartmannSetting = "physics.hartmann";

/// @return Whether the Hartmann number is 0 at a run of the file: it is 0, or it is the first or the last number of its range, which are the only places that a range of numbers that are
/// not below 0 can have a 0.
bool hartmannMayBeZero(const SimulationConfig& config) {
    const ValueRange* range = config.sweep.find(kHartmannSetting);
    if (!range) return config.hartmann == 0.0;
    return range->first() == 0.0 || range->at(range->size() - 1) == 0.0;
}

/// @return What is wrong with a file that divides the scale of gravity by a Hartmann number that it lets be 0; or nothing.
std::vector<std::string> divisionByAZeroHartmannProblems(const SimulationConfig& config) {
    if (!config.divideGravitationalScaleByHartmann || !hartmannMayBeZero(config)) return {};
    const std::string where = config.sweep.find(kHartmannSetting) ? "0 at one point of its range" : "0";
    return {"physics.divide_gravitational_scale_by_hartmann_number is on, but physics.hartmann is " + where + ", so the scale would be divided by zero."};
}

/// @return What is wrong with ranges that, with the runs at each of their points, make more runs than a whole number counts; or nothing.
std::vector<std::string> tooManyRunsProblems(const SimulationConfig& config) {
    if (config.totalRuns() <= (size_t)std::numeric_limits<int>::max()) return {};
    return {"The ranges " + config.sweep.describeAxes() + " make more runs than the program can count: at most " + std::to_string(std::numeric_limits<int>::max()) +
            " runs can be made, and " + std::to_string(config.numberOfRuns) + " runs at each point (program.what_to_do_with_this_file) make that many in all. Give the ranges fewer values, or fewer runs."};
}

/// @return Whether `position` lies in a cavity of length `length`, which spans 0 to `length`.
bool isInsideTheCavity(double position, double length) { return position >= 0.0 && position <= length; }

/// @return What is wrong with the position of the history probe along `axis`, if it lies outside the cavity; or nothing.
std::vector<std::string> historyProbeProblems(const SimulationConfig& config, size_t axis) {
    const std::optional<double>& position = config.historyProbePosition[axis];
    const double length = config.cavityLengths()[axis];
    if (!position || isInsideTheCavity(*position, length)) return {};
    return {plain_text::textOf("history_probe_position.", axisLetters[axis], " is ", *position, ", outside the cavity, which spans 0 to ", length, " along ", axisLetters[axis], ".")};
}

/// @return What is wrong with each position of the extra history probes along `axis` that lies outside the cavity.
std::vector<std::string> extraProbePositionProblems(const SimulationConfig& config, size_t axis) {
    std::vector<std::string> problems;
    const std::vector<double>& positions = config.extraHistoryProbePositions[axis];
    const double length = config.cavityLengths()[axis];
    for (size_t probe = 0; probe < positions.size(); ++probe)
        if (!isInsideTheCavity(positions[probe], length))
            problems.push_back(plain_text::textOf("history_probe_extra_positions.", axisLetters[axis], " has ", positions[probe], " as entry ", probe + 1,
                                                  ", outside the cavity, which spans 0 to ", length, " along ", axisLetters[axis], "."));
    return problems;
}

/// @return The largest magnitude that the amplitude of the sine law along `axis` may have before its grid lines cross: 1/(2 pi times the number of waves).
double largestSineAmplitude(const SimulationConfig& config, size_t axis) { return 1.0 / (2.0 * kPi * config.meshSineWaves[axis]); }

/// @return Whether the sine law of the mesh, which the file does not replace with grid lines of its own, folds the mesh over along `axis`: its amplitude is too large for its waves.
bool sineLawFoldsTheMesh(const SimulationConfig& config, size_t axis) {
    return !config.meshGridLinesFile && config.meshSineDistortionEnabled && std::fabs(config.meshSineAmplitude[axis]) >= largestSineAmplitude(config, axis);
}

/// @return What is wrong with the amplitude of the sine law along `axis`, if the grid lines would cross; or nothing.
std::vector<std::string> sineAmplitudeProblems(const SimulationConfig& config, size_t axis) {
    if (!sineLawFoldsTheMesh(config, axis)) return {};
    return {plain_text::textOf("mesh_sine_distortion_amplitude.", axisLetters[axis], " is ", config.meshSineAmplitude[axis], "; with ", config.meshSineWaves[axis],
                               " wave(s) its magnitude must stay below 1/(2 pi * ", config.meshSineWaves[axis], ") = ", largestSineAmplitude(config, axis), " or the grid lines cross and the mesh folds over.")};
}

/// @return What is wrong with the probes and the sine law of the mesh along `axis`.
std::vector<std::string> cavityProblemsAlong(const SimulationConfig& config, size_t axis) {
    return plain_text::concatenated({historyProbeProblems(config, axis), extraProbePositionProblems(config, axis), sineAmplitudeProblems(config, axis)});
}

/// @return What is wrong with the probes and the sine law of the mesh, axis after axis.
std::vector<std::string> cavityProblems(const SimulationConfig& config) {
    std::vector<std::string> problems;
    for (size_t axis = 0; axis < 3; ++axis) problems = plain_text::concatenated({problems, cavityProblemsAlong(config, axis)});
    return problems;
}

/// @return Whether the lists of extra history probe positions that are not empty differ in length.
bool extraProbeListsDifferInLength(const SimulationConfig& config) {
    for (size_t axis = 0; axis < 3; ++axis) {
        const size_t length = config.extraHistoryProbePositions[axis].size();
        if (length != 0 && length != config.extraHistoryProbeCount()) return true;
    }
    return false;
}

/// @return What each list of extra history probe positions that is not empty says of its length, such as "history_probe_extra_positions.x has 2 entries".
std::vector<std::string> lengthsOfTheExtraProbeLists(const SimulationConfig& config) {
    std::vector<std::string> lengths;
    for (size_t axis = 0; axis < 3; ++axis) {
        const size_t length = config.extraHistoryProbePositions[axis].size();
        if (length != 0) lengths.push_back(plain_text::textOf("history_probe_extra_positions.", axisLetters[axis], " has ", length, length == 1 ? " entry" : " entries"));
    }
    return lengths;
}

/// @return What is wrong with lists of extra history probe positions that differ in length; or nothing.
std::vector<std::string> extraProbeListLengthProblems(const SimulationConfig& config) {
    if (!extraProbeListsDifferInLength(config)) return {};
    return {"The lists of extra history probe positions must be as long as each other, because entry k of each is the position of extra probe k "
            "(a list that is empty puts every extra probe at the middle cell along its axis), but " + plain_text::commaSeparated(lengthsOfTheExtraProbeLists(config)) + "."};
}

/// @return What is wrong with lists that give more extra history probes than the program allows; or nothing.
std::vector<std::string> tooManyExtraProbesProblems(const SimulationConfig& config) {
    if (config.extraHistoryProbeCount() <= kMaxExtraHistoryProbes) return {};
    return {"The lists of extra history probe positions give " + std::to_string(config.extraHistoryProbeCount()) + " extra probes, but at most " +
            std::to_string(kMaxExtraHistoryProbes) + " are allowed, because each keeps its own file open for the whole run and an operating system allows a program only so many open files."};
}

/// @return What is wrong with extra history probes that have no History files to be written in, because History.dat is off; or nothing.
std::vector<std::string> extraProbesWithoutHistoryProblems(const SimulationConfig& config) {
    const size_t extraProbes = config.extraHistoryProbeCount();
    if (extraProbes == 0 || config.writeSerieAndHistory) return {};
    return {"The lists of extra history probe positions give " + std::to_string(extraProbes) + (extraProbes == 1 ? " extra probe" : " extra probes") +
            ", but output.write_serie_dat_and_history_dat_every_this_many_time_steps is false, and the History files of the extra probes are written only while it is a number."};
}

/// @return What is wrong with the file of grid line positions, which is found when the file is read; or nothing.
std::vector<std::string> gridLineFileProblems(const SimulationConfig& config) {
    if (!config.meshGridLinesFile) return {};
    try {
        grid_line_file::read(*config.meshGridLinesFile, config.gridIntervals, config.cavityLengths());
    } catch (const std::exception& error) {
        return {std::string("mesh.read_grid_line_positions_from_this_file: ") + error.what()};
    }
    return {};
}

/// @return What is wrong with interpolating a restart file onto a grid whose lines a file gives, since the lines of the restart file's own grid are not known; or nothing.
std::vector<std::string> interpolationOntoGridLineFileProblems(const SimulationConfig& config) {
    if (!config.meshGridLinesFile || !config.interpolateRestartOntoThisGrid) return {};
    return {"restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs is on, but mesh.read_grid_line_positions_from_this_file is set, "
            "and the grid lines of the restart file's own grid are not known."};
}

/// @return What is wrong with a pressure average that is asked for when no averages are accumulated; or nothing.
std::vector<std::string> pressureAverageProblems(const SimulationConfig& config) {
    if (!config.writePressureAverage || config.timeAveragingEnabled) return {};
    return {"output.write_pres_av_dat_pressure_average is on, but time_averaging.accumulate_time_averages_and_fourier_modes is off, so there is no pressure average to write."};
}

/// @return What is wrong with writing Conv.ddd for a grid whose largest array no Fortran record can hold; or nothing.
std::vector<std::string> convDddTooLargeProblems(const SimulationConfig& config) {
    if (!config.alsoWriteConvDdd) return {};
    const uint64_t bytes = ConvDdd::largestRecordBytes(config.gridIntervals);
    if (bytes <= ConvDdd::kLargestRecordBytes) return {};
    return {plain_text::textOf("restart.also_write_the_original_fortran_conv_ddd_beside_each_checkpoint is on, but on a grid of ", plain_text::countsText(config.gridIntervals, " x "),
                               " intervals the largest array of Conv.ddd would be ", bytes, " bytes, more than the ", ConvDdd::kLargestRecordBytes,
                               " bytes (2 GiB) that one Fortran record can hold here. Set it to false; checkpoint.cfdc, which has no such limit, is written either way.")};
}

/// @return What is wrong with settings of a restart that the file gives while it names no restart file; or nothing.
std::vector<std::string> restartSettingsWithoutAFileProblems(const SimulationConfig& config) {
    std::vector<std::string> problems;
    if (config.restartFile) return problems;
    if (config.restartResetClock) problems.push_back("restart.reset_clock_to_zero_after_reading is on, but restart.resume_from_this_restart_file is null, so there is no clock to reset.");
    if (config.interpolateRestartOntoThisGrid)
        problems.push_back("restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs is on, but restart.resume_from_this_restart_file is null, so there is no file to interpolate.");
    if (config.restartFormat != RestartFormat::DetectFromFile)
        problems.push_back("restart.restart_file_format names a format, but restart.resume_from_this_restart_file is null, so there is no file to read.");
    return problems;
}

/// @return What is wrong with a start-up that one of its two settings gives and the other does not; or nothing.
std::vector<std::string> halfAStartUpProblems(const SimulationConfig& config) {
    const bool hasStep = config.startUpTimeStep > 0.0, hasTime = config.startUpDuration > 0.0;
    if (hasStep == hasTime) return {};
    const std::string given = hasStep ? "numerics.start_up_time_step_size" : "numerics.start_up_total_time", missing = hasStep ? "numerics.start_up_total_time" : "numerics.start_up_time_step_size";
    return {given + " is a number, but " + missing + " is false, so the start-up has no " + (hasStep ? "time to take" : "time step") + ". Give both, or neither."};
}

/// @return What is wrong with a start-up whose time step is not below the run's; or nothing.
std::vector<std::string> startUpStepNotBelowTheRunsProblems(const SimulationConfig& config) {
    if (!config.hasStartUp() || config.startUpTimeStep < config.timeStep) return {};
    return {plain_text::textOf("numerics.start_up_time_step_size is ", plain_text::numberText(config.startUpTimeStep), ", which is not below numerics.time_step_size, ", plain_text::numberText(config.timeStep),
                               ". The start-up takes steps smaller than the run's, or it has no purpose.")};
}

/// @return What is wrong with a start-up that a run asks for while it resumes from a restart file; or nothing.
std::vector<std::string> startUpWithARestartFileProblems(const SimulationConfig& config) {
    if (!config.hasStartUp() || !config.restartFile) return {};
    return {"numerics.start_up_time_step_size and numerics.start_up_total_time are numbers, but restart.resume_from_this_restart_file names a file, and a run that resumes takes no "
            "start-up, since the flow in the file has settled. Set both to false."};
}

/// @return What is wrong with the settings of the start-up; or nothing.
std::vector<std::string> startUpProblems(const SimulationConfig& config) {
    return plain_text::concatenated({halfAStartUpProblems(config), startUpStepNotBelowTheRunsProblems(config), startUpWithARestartFileProblems(config)});
}

} // namespace

std::vector<std::string> crossCheck(const SimulationConfig& config) {
    return plain_text::concatenated({divisionByAZeroHartmannProblems(config), tooManyRunsProblems(config), cavityProblems(config), extraProbeListLengthProblems(config),
                                     tooManyExtraProbesProblems(config), extraProbesWithoutHistoryProblems(config), gridLineFileProblems(config),
                                     interpolationOntoGridLineFileProblems(config), starting_fields::problemsWithTheStart(config), pressureAverageProblems(config),
                                     convDddTooLargeProblems(config), restartSettingsWithoutAFileProblems(config), startUpProblems(config), lyapunovProblems(config)});
}

namespace {

/// @brief What the translators of earlier versions found in a file.
struct EarlierForm {
    bool saidTheEarlierAction = false;     ///< The file gave the earlier value of program.what_to_do_with_this_file that asked for a measurement of the Lyapunov exponents, which is now "run".
    bool gaveEarlierRunSettings = false;   ///< The file gave a setting of earlier versions for the number of runs, the GPUs to use, or what is on or off and has a number.

    /// @return Whether the file was written for an earlier version, which ignored what a measurement does not use.
    bool any() const { return saidTheEarlierAction || gaveEarlierRunSettings; }
};

/// @brief Rewrites the settings of earlier versions in `root` as the settings that took their place, and notes what cannot be carried over in `problems`.
/// @return What the file gave of the earlier forms.
EarlierForm translateEarlierSettings(json& root, Problems& problems) {
    EarlierForm earlier;
    for (const std::string& problem : backward_compatible::OldInitialSettings(root).translate()) problems.add(problem);
    earlier.saidTheEarlierAction = backward_compatible::OldLyapunovAction(root).translate();
    backward_compatible::OldRunSettings runSettings(root);
    for (const std::string& problem : runSettings.translate()) problems.add(problem);
    earlier.gaveEarlierRunSettings = runSettings.foundEarlierSettings();
    return earlier;
}

/// @brief Gives the GPUs that program.use_gpus lists to the engines of the measurement, where the file asks for one measurement of the Lyapunov exponents; they stay with the runs otherwise.
void putUseGpusWhereTheFileUsesThem(SimulationConfig& config) {
    if (!config.gpuOfEachRunAtTheSameTime || config.totalRuns() != 1 || !config.lyapunov.isAsked()) return;
    config.lyapunov.gpuOfEachEngine = config.gpuOfEachRunAtTheSameTime;
    config.gpuOfEachRunAtTheSameTime.reset();
}

/// @return What is wrong with a file that lists the GPUs to use and also gives where fields go, which the list makes of no use: the fields of every solver are on its GPU; or nothing.
std::vector<std::string> fieldPlacementWithUseGpusProblems(const LoadedConfig& loaded) {
    if (!loaded.config.gpuOfEachRunAtTheSameTime && !loaded.config.lyapunov.gpuOfEachEngine) return {};
    std::vector<std::string> placements;
    for (const Setting& setting : allSettings())
        if (setting.name == kFieldGpuSettingName && loaded.settingsGivenByFile.count(setting.path())) placements.push_back(setting.path());
    if (placements.empty()) return {};
    return {std::string("The file gives ") + kUseGpusSetting + ", which puts a complete solver with every field on each GPU that it lists, and also gives " + plain_text::commaSeparated(placements) +
            ", which place fields on GPUs and would do nothing. Leave them out."};
}

/// @return Whether a setting that is a switch, or false or a number, is on in `config`: the switch is true, or it is a number.
bool isOn(const Setting& setting, const SimulationConfig& config) {
    const json value = setting.valueOf(config);
    return value.is_boolean() ? value.get<bool>() : value.is_number();
}

/// @brief Switches off the settings that write or print in a file that measures the Lyapunov exponents, which leaves them out or gives them as false; one that it gives as on is noted.
/// @return The paths of the settings that the file gave as on, which it may not; none for a file that does not measure.
std::vector<std::string> switchOffWhatAMeasurementDoesNotDo(LoadedConfig& loaded) {
    std::vector<std::string> givenOn;
    if (!loaded.config.measuresLyapunovExponents()) return givenOn;
    for (const std::string& path : settingsAMeasurementDoesNotUse()) {
        const Setting& setting = *findSettingByPath(path);
        if (loaded.settingsGivenByFile.count(path) && isOn(setting, loaded.config)) givenOn.push_back(path);
        setting.assign(loaded.config, json(false));
    }
    return givenOn;
}

/// @return What is wrong with a file that measures the Lyapunov exponents and switches on settings that write or print, `givenOn`, which a measurement never does; or nothing.
std::vector<std::string> outputsOfAMeasurementProblems(const std::vector<std::string>& givenOn) {
    if (givenOn.empty()) return {};
    return {kAskingToMeasure + "writes only its progress file and prints nothing while it goes, but the file switches on " + plain_text::commaSeparated(givenOn) + ". Leave them out, or give them as false."};
}

/// @brief Switches off what a measurement does not do, and notes in `problems` the settings that the file switched on, unless it is one of earlier versions, which ignored them.
void addProblemsOfWhatAMeasurementDoesNot(LoadedConfig& loaded, const EarlierForm& earlier, Problems& problems) {
    const std::vector<std::string> givenOn = switchOffWhatAMeasurementDoesNotDo(loaded);
    if (earlier.any()) return;
    for (const std::string& problem : outputsOfAMeasurementProblems(givenOn)) problems.add(problem);
}

/// @brief Takes numerics.stop_early_when_largest_residual_is_below as false in a file that measures the Lyapunov exponents and does not give it: for a run it is 1e-06, which a measurement would take as how
/// little its estimates may differ by, and a measurement that compares none takes every interval.
void takeNoResidualStopWhereAMeasurementGivesNone(LoadedConfig& loaded) {
    if (!loaded.config.measuresLyapunovExponents() || loaded.settingsGivenByFile.count(kSettleToleranceSetting)) return;
    loaded.config.epsConvergence = 0.0;
}

/// @brief Notes in `problems` what is wrong with settings that were all read: where the GPUs to use go, what a measurement does not do, what the settings together say, and a file that asks, in the way of earlier versions, to measure without giving the settings.
void addProblemsOfTheSettingsTogether(LoadedConfig& loaded, const EarlierForm& earlier, Problems& problems) {
    putUseGpusWhereTheFileUsesThem(loaded.config);
    takeNoResidualStopWhereAMeasurementGivesNone(loaded);
    addProblemsOfWhatAMeasurementDoesNot(loaded, earlier, problems);
    for (const std::string& problem : fieldPlacementWithUseGpusProblems(loaded)) problems.add(problem);
    for (const std::string& problem : crossCheck(loaded.config)) problems.add(problem);
    for (const std::string& problem : earlierActionWithoutSettingsProblems(loaded.config, earlier.saidTheEarlierAction)) problems.add(problem);
}

/// @return The configuration that the entries of `root`, which is the parse of `text`, give; the problems with them, and with the settings that are missing, are noted in `problems`.
LoadedConfig loadedFromEntries(const std::string& text, const json& root, Problems& problems) {
    Walk walked;
    walk(root, "", walked, problems);
    LoadedConfig loaded;
    loaded.text = text;
    const std::set<const Setting*> given = settingsGiven(walked, problems);
    applyInTableOrder(walked, loaded, problems);
    checkRequired(walked, given, problems);
    return loaded;
}

/// @return The configuration that `text`, which `source` names, gives; its problems, if it has any, are noted in `problems`.
/// @throws std::runtime_error if `text` is not JSON, or not one object.
LoadedConfig loadedNotingProblems(const std::string& text, const std::string& source, Problems& problems) {
    json root = parseText(text, source, problems);
    if (!root.is_object()) throw std::runtime_error(source + " must hold one JSON object whose entries are the sections of the configuration.");
    const EarlierForm earlier = translateEarlierSettings(root, problems);
    LoadedConfig loaded = loadedFromEntries(text, root, problems);
    if (!problems.any()) addProblemsOfTheSettingsTogether(loaded, earlier, problems);
    return loaded;
}

} // namespace

LoadedConfig loadConfig(const std::string& text, const std::string& source) {
    Problems problems;
    LoadedConfig loaded = loadedNotingProblems(text, source, problems);
    if (problems.any()) throw std::runtime_error(problems.message(source));
    return loaded;
}

} // namespace config_schema
