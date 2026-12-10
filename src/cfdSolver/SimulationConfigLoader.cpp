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
#include "setup/ConvDdd.h"
#include "setup/GridLineFile.h"
#include "setup/InitialFieldsFile.h"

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

/// @return `text` in lower case.
std::string lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    return text;
}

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

/// @return `names` with each earlier section path replaced by its current path, and repeats removed.
std::vector<std::string> currentSectionPaths(const std::vector<std::string>& names) {
    std::vector<std::string> current;
    for (const std::string& name : names) {
        const SectionInfo* section = findSection(name);
        const std::string path = section ? section->path : name;
        if (std::find(current.begin(), current.end(), path) == current.end()) current.push_back(path);
    }
    return current;
}

/// @return `names`, which are names or earlier names of settings of `section`, with each earlier name replaced by the current one, and repeats removed.
std::vector<std::string> currentSettingNames(const std::string& section, const std::vector<std::string>& names) {
    std::vector<std::string> current;
    for (const std::string& name : names) {
        const Setting* setting = findSetting(section, name);
        const std::string path = setting ? setting->name : name;
        if (std::find(current.begin(), current.end(), path) == current.end()) current.push_back(path);
    }
    return current;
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

/// @brief Reads the text and notes each key that an object holds twice.
json parseText(const std::string& text, const std::string& source, Problems& problems) {
    std::vector<std::string> objectKeys;
    std::vector<std::set<std::string>> keysSeen;
    std::string pendingKey;
    const auto join = [&objectKeys]() {
        std::string path;
        for (const std::string& key : objectKeys) path += (path.empty() || key.empty() ? "" : ".") + key;
        return path.empty() ? std::string("the top level") : path;
    };
    const auto callback = [&](int, json::parse_event_t event, json& parsed) {
        if (event == json::parse_event_t::object_start) {
            objectKeys.push_back(pendingKey);
            keysSeen.emplace_back();
            pendingKey.clear();
        } else if (event == json::parse_event_t::object_end) {
            objectKeys.pop_back();
            keysSeen.pop_back();
        } else if (event == json::parse_event_t::key) {
            const std::string key = parsed.get<std::string>();
            if (!keysSeen.back().insert(key).second)
                problems.add("\"" + key + "\" appears twice in " + join() + "; the second would silently replace the first, so remove one.");
            pendingKey = key;
        }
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
    std::string writtenPath;
    const json* value;
};

/// @brief What walking the file found.
struct Walk {
    std::vector<Found> found;
    std::set<std::string> sectionsPresent; ///< Canonical paths of the sections the file has.
};

/// @return The paths and earlier paths of every section.
std::vector<std::string> everySectionPath() {
    std::vector<std::string> paths;
    for (const SectionInfo& section : allSections()) {
        paths.push_back(section.path);
        for (const std::string& earlier : section.earlierPaths) paths.push_back(earlier);
    }
    return paths;
}

/// @return The names and earlier names of the settings of the section `canonical`.
std::vector<std::string> everyNameIn(const std::string& canonical) {
    std::vector<std::string> names;
    for (const Setting& setting : allSettings()) {
        if (setting.section != canonical) continue;
        names.push_back(setting.name);
        for (const std::string& earlier : setting.earlierNames) names.push_back(earlier);
    }
    return names;
}

/// @return The settings, in any section, that go by `key`.
std::vector<const Setting*> settingsNamed(const std::string& key) {
    std::vector<const Setting*> named;
    for (const Setting& setting : allSettings()) {
        if (setting.name == key || std::find(setting.earlierNames.begin(), setting.earlierNames.end(), key) != setting.earlierNames.end())
            named.push_back(&setting);
    }
    return named;
}

/**
 * @brief Walks one object of the file, collecting the settings it holds and noting what it cannot place.
 *
 * An entry whose value is an object is a section, unless its name is that of a setting of the section it sits in: then it is a
 * setting given a value of the wrong type, and apply() says so, rather than the entry being called an unknown section.
 */
void walk(const json& object, const std::string& path, Walk& result, Problems& problems) {
    for (const auto& item : object.items()) {
        const std::string& key = item.key();
        if (!key.empty() && key[0] == '_') continue;
        const std::string written = path.empty() ? key : path + "." + key;
        const std::vector<const Setting*> movedHere = findSettingsEarlierWrittenAt(written);
        if (!movedHere.empty()) {
            for (const Setting* setting : movedHere) {
                result.found.push_back({setting, written, &item.value()});
                result.sectionsPresent.insert(setting->section);
            }
            continue;
        }
        const bool namesASetting = !path.empty() && findSetting(path, key) != nullptr;
        if (item.value().is_object() && !namesASetting) {
            const SectionInfo* section = findSection(written);
            if (!section && isEarlierGroup(written)) {
                walk(item.value(), written, result, problems);
                continue;
            }
            if (!section) {
                problems.add("\"" + written + "\" is not a section the program knows." + didYouMean(currentSectionPaths(closestNames(written, everySectionPath()))) +
                             " Its contents were not checked.");
                continue;
            }
            result.sectionsPresent.insert(section->path);
            walk(item.value(), written, result, problems);
            continue;
        }
        if (path.empty()) {
            const std::vector<const Setting*> homes = settingsNamed(key);
            std::string hint = homes.empty() ? "" : " \"" + key + "\" is a setting of the \"" + homes.front()->section + "\" section.";
            problems.add("\"" + key + "\" sits at the top level of the file, where only sections belong." + hint +
                         " A note to yourself is fine if its name starts with an underscore.");
            continue;
        }
        const Setting* setting = findSetting(path, key);
        if (!setting) {
            const SectionInfo* section = findSection(path);
            std::string hint = section ? didYouMean(currentSettingNames(section->path, closestNames(key, everyNameIn(section->path)))) : "";
            const std::vector<const Setting*> homes = settingsNamed(key);
            if (!homes.empty()) hint += " A setting by that name belongs in the \"" + homes.front()->section + "\" section.";
            problems.add("\"" + written + "\" is not a setting the program knows." + hint);
            continue;
        }
        result.found.push_back({setting, written, &item.value()});
        if (key == setting->name) continue;
        for (const Setting& other : allSettings())
            if (&other != setting && other.section == setting->section &&
                std::find(other.earlierNames.begin(), other.earlierNames.end(), key) != other.earlierNames.end())
                result.found.push_back({&other, written, &item.value()});
    }
}

/// @return `written`, with the setting's current path added when the file used an earlier name.
std::string labelOf(const Setting& setting, const std::string& written) {
    return written == setting.path() ? written : written + " (now named " + setting.path() + ")";
}

/// @return The option a choice's value names, or nullptr.
const ChoiceOption* matchOption(const Setting& setting, const std::string& typed) {
    const std::string wanted = lower(typed);
    for (const ChoiceOption& option : setting.choices) {
        if (lower(option.name) == wanted) return &option;
        for (const std::string& other : option.otherSpellings)
            if (lower(other) == wanted) return &option;
    }
    return nullptr;
}

/// @brief Checks one value against its setting and stores it; notes the problem if it does not fit.
void apply(const Found& found, SimulationConfig& config, Problems& problems) {
    const Setting& setting = *found.setting;
    const json& value = *found.value;
    const std::string label = labelOf(setting, found.writtenPath);
    if (value.is_null()) {
        if (setting.mayBeNull) {
            setting.assign(config, value);
        } else {
            problems.add(label + " is null, which this setting does not accept; give it a value.");
        }
        return;
    }
    const auto outsideRange = [&](double number) {
        if (setting.range.contains(number)) return false;
        std::ostringstream text;
        text << label << " must be " << setting.range.describe() << ", but the file gives " << number << ".";
        problems.add(text.str());
        return true;
    };
    switch (setting.kind) {
        case ValueKind::WholeNumber: {
            const bool wholeFloat = value.is_number_float() && std::isfinite(value.get<double>()) && value.get<double>() == std::floor(value.get<double>());
            if (!value.is_number_integer() && !wholeFloat) {
                problems.add(label + " must be a whole number, but the file gives " + shown(value) + " (" + typeName(value) + ").");
                return;
            }
            const double number = value.get<double>();
            if (number < (double)std::numeric_limits<int>::min() || number > (double)std::numeric_limits<int>::max()) {
                problems.add(label + " is too large to be a whole-number setting: " + shown(value) + ".");
                return;
            }
            if (outsideRange(number)) return;
            setting.assign(config, json((int)number));
            return;
        }
        case ValueKind::RealNumber: {
            if (!value.is_number()) {
                problems.add(label + " must be a number, but the file gives " + shown(value) + " (" + typeName(value) + ").");
                return;
            }
            if (outsideRange(value.get<double>())) return;
            setting.assign(config, value);
            return;
        }
        case ValueKind::Switch: {
            if (!value.is_boolean()) {
                problems.add(label + " must be true or false (written without quotes, and not 0 or 1), but the file gives " + shown(value) + ".");
                return;
            }
            setting.assign(config, value);
            return;
        }
        case ValueKind::Text: {
            if (!value.is_string()) {
                problems.add(label + " must be text in quotes, but the file gives " + shown(value) + " (" + typeName(value) + ").");
                return;
            }
            setting.assign(config, value);
            return;
        }
        case ValueKind::RealNumberList: {
            if (!value.is_array()) {
                problems.add(label + " must be a list of numbers such as [1.5, 2.5], but the file gives " + shown(value) + " (" + typeName(value) + ").");
                return;
            }
            for (size_t i = 0; i < value.size(); ++i) {
                if (!value[i].is_number()) {
                    problems.add(label + " must hold only numbers, but entry " + std::to_string(i + 1) + " is " + shown(value[i]) + ".");
                    return;
                }
            }
            setting.assign(config, value);
            return;
        }
        case ValueKind::Choice: {
            if (!value.is_string()) {
                problems.add(label + " must be one of " + quoted([&] {
                                 std::vector<std::string> names;
                                 for (const ChoiceOption& option : setting.choices) names.push_back(option.name);
                                 return names;
                             }()) + " (in quotes), but the file gives " + shown(value) + ".");
                return;
            }
            const std::string typed = value.get<std::string>();
            const ChoiceOption* option = matchOption(setting, typed);
            if (!option) {
                std::vector<std::string> names, spellings;
                for (const ChoiceOption& each : setting.choices) {
                    names.push_back(each.name);
                    spellings.push_back(each.name);
                    for (const std::string& other : each.otherSpellings) spellings.push_back(other);
                }
                problems.add(label + " = \"" + typed + "\" is not valid; it must be one of " + quoted(names) + "." + didYouMean(closestNames(typed, spellings)));
                return;
            }
            setting.assign(config, json(option->name));
            return;
        }
    }
}

/// @brief Notes each required setting the file lacks. A whole missing section is one problem.
void checkRequired(const Walk& walked, const std::set<const Setting*>& given, Problems& problems) {
    std::map<std::string, std::vector<const Setting*>> missingBySection;
    for (const Setting& setting : allSettings())
        if (setting.isRequired && !given.count(&setting)) missingBySection[setting.section].push_back(&setting);
    for (const SectionInfo& section : allSections()) {
        const auto missing = missingBySection.find(section.path);
        if (missing == missingBySection.end()) continue;
        if (!walked.sectionsPresent.count(section.path)) {
            std::string names;
            for (const Setting* setting : missing->second) names += (names.empty() ? "" : ", ") + setting->name;
            problems.add("config is missing the required \"" + section.path + "\" section, which must give: " + names + ".");
            continue;
        }
        for (const Setting* setting : missing->second) {
            std::string earlier = setting->earlierNames.empty() ? "" : " (earlier files called it \"" + setting->earlierNames.front() + "\")";
            problems.add(setting->path() + " is required but missing from the config file" + earlier + ".");
        }
    }
}

} // namespace

std::vector<std::string> crossCheck(const SimulationConfig& config) {
    std::vector<std::string> problems;
    if (config.divideGravitationalScaleByHartmann && config.hartmann == 0.0)
        problems.push_back("physics.divide_gravitational_scale_by_hartmann_number is on, but physics.hartmann is 0, so the scale would be divided by zero.");

    const XYZ<double> lengths(config.aspectRatio, config.widthRatio, 1.0);
    for (size_t axis = 0; axis < 3; ++axis) {
        const std::optional<double>& position = config.historyProbePosition[axis];
        if (position && (*position < 0.0 || *position > lengths[axis])) {
            std::ostringstream text;
            text << "history_probe_position." << axisLetters[axis] << " is " << *position << ", outside the cavity, which spans 0 to " << lengths[axis]
                 << " along " << axisLetters[axis] << ".";
            problems.push_back(text.str());
        }
        const std::vector<double>& extraPositions = config.extraHistoryProbePositions[axis];
        for (size_t probe = 0; probe < extraPositions.size(); ++probe) {
            if (extraPositions[probe] >= 0.0 && extraPositions[probe] <= lengths[axis]) continue;
            std::ostringstream text;
            text << "history_probe_extra_positions." << axisLetters[axis] << " has " << extraPositions[probe] << " as entry " << probe + 1
                 << ", outside the cavity, which spans 0 to " << lengths[axis] << " along " << axisLetters[axis] << ".";
            problems.push_back(text.str());
        }
        const double largestAmplitude = 1.0 / (2.0 * kPi * config.meshSineWaves[axis]);
        if (!config.meshGridLinesFile && config.meshSineDistortionEnabled && std::fabs(config.meshSineAmplitude[axis]) >= largestAmplitude) {
            std::ostringstream text;
            text << "mesh_sine_distortion_amplitude." << axisLetters[axis] << " is " << config.meshSineAmplitude[axis]
                 << "; with " << config.meshSineWaves[axis] << " wave(s) its magnitude must stay below 1/(2 pi * " << config.meshSineWaves[axis]
                 << ") = " << largestAmplitude << " or the grid lines cross and the mesh folds over.";
            problems.push_back(text.str());
        }
    }

    const size_t extraProbes = config.extraHistoryProbeCount();
    std::string listedLengths;
    bool listsDiffer = false;
    for (size_t axis = 0; axis < 3; ++axis) {
        const size_t length = config.extraHistoryProbePositions[axis].size();
        if (length == 0) continue;
        listsDiffer = listsDiffer || length != extraProbes;
        listedLengths += (listedLengths.empty() ? "" : ", ") + std::string("history_probe_extra_positions.") + axisLetters[axis] + " has " +
                         std::to_string(length) + (length == 1 ? " entry" : " entries");
    }
    if (listsDiffer)
        problems.push_back("The lists of extra history probe positions must be as long as each other, because entry k of each is the position of extra probe k "
                           "(a list that is empty puts every extra probe at the middle cell along its axis), but " + listedLengths + ".");
    if (extraProbes > kMaxExtraHistoryProbes)
        problems.push_back("The lists of extra history probe positions give " + std::to_string(extraProbes) + " extra probes, but at most " +
                           std::to_string(kMaxExtraHistoryProbes) + " are allowed, because each keeps its own file open for the whole run and an operating system allows a program only so many open files.");
    if (extraProbes > 0 && !config.writeSerieAndHistory)
        problems.push_back("The lists of extra history probe positions give " + std::to_string(extraProbes) + (extraProbes == 1 ? " extra probe" : " extra probes") +
                           ", but output.write_serie_dat_and_history_dat is off, and the History files of the extra probes are written only while it is on.");

    if (config.meshGridLinesFile) {
        try {
            grid_line_file::read(*config.meshGridLinesFile, config.gridIntervals, lengths);
        } catch (const std::exception& error) {
            problems.push_back(std::string("mesh.read_grid_line_positions_from_this_file: ") + error.what());
        }
        if (config.interpolateRestartOntoThisGrid)
            problems.push_back("restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs is on, but mesh.read_grid_line_positions_from_this_file is set, "
                               "and the grid lines of the restart file's own grid are not known.");
    }

    if (config.initialFieldsFile) {
        if (config.restartFile)
            problems.push_back("initial_conditions.read_initial_fields_from_this_file and restart.resume_from_this_restart_file are both set, but a run that resumes takes "
                               "every field from its restart file, so nothing is left for the initial fields file to set. Set one of them to null.");
        try {
            const StaggeredGrid grid(config);
            if (config.precision == Precision::Single) initial_fields_file::check<float>(*config.initialFieldsFile, grid);
            else initial_fields_file::check<double>(*config.initialFieldsFile, grid);
        } catch (const std::exception& error) {
            problems.push_back(std::string("initial_conditions.read_initial_fields_from_this_file: ") + error.what());
        }
    }

    if (config.writePressureAverage && !config.timeAveragingEnabled)
        problems.push_back("output.write_pres_av_dat_pressure_average is on, but time_averaging.accumulate_time_averages_and_fourier_modes is off, so there is no pressure average to write.");

    if (config.alsoWriteConvDdd) {
        const uint64_t bytes = ConvDdd::largestRecordBytes(config.gridIntervals);
        if (bytes > ConvDdd::kLargestRecordBytes) {
            std::ostringstream text;
            text << "restart.also_write_the_original_fortran_conv_ddd_beside_each_checkpoint is on, but on a grid of " << config.gridIntervals.x << " x "
                 << config.gridIntervals.y << " x " << config.gridIntervals.z << " intervals the largest array of Conv.ddd would be " << bytes << " bytes, more than the "
                 << ConvDdd::kLargestRecordBytes << " bytes (2 GiB) that one Fortran record can hold here. Set it to false; checkpoint.cfdc, which has no such limit, is written either way.";
            problems.push_back(text.str());
        }
    }

    if (!config.restartFile) {
        if (config.restartResetClock)
            problems.push_back("restart.reset_clock_to_zero_after_reading is on, but restart.resume_from_this_restart_file is null, so there is no clock to reset.");
        if (config.interpolateRestartOntoThisGrid)
            problems.push_back("restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs is on, but restart.resume_from_this_restart_file is null, so there is no file to interpolate.");
        if (config.restartFormat != RestartFormat::DetectFromFile)
            problems.push_back("restart.restart_file_format names a format, but restart.resume_from_this_restart_file is null, so there is no file to read.");
    }
    return problems;
}

LoadedConfig loadConfig(const std::string& text, const std::string& source) {
    Problems problems;
    const json root = parseText(text, source, problems);
    if (!root.is_object()) throw std::runtime_error(source + " must hold one JSON object whose entries are the sections of the configuration.");

    Walk walked;
    walk(root, "", walked, problems);

    LoadedConfig loaded;
    loaded.text = text;
    std::map<const Setting*, std::string> writtenAs;
    std::set<const Setting*> given;
    for (const Found& found : walked.found) {
        const auto earlier = writtenAs.find(found.setting);
        if (earlier != writtenAs.end()) {
            problems.add("\"" + found.writtenPath + "\" and \"" + earlier->second + "\" are the same setting, " + found.setting->path() + ", given twice.");
            continue;
        }
        writtenAs[found.setting] = found.writtenPath;
        given.insert(found.setting);
    }
    for (const Setting& setting : allSettings()) {
        for (const Found& found : walked.found) {
            if (found.setting != &setting || writtenAs[found.setting] != found.writtenPath) continue;
            apply(found, loaded.config, problems);
            loaded.settingsGivenByFile.insert(setting.path());
        }
    }
    checkRequired(walked, given, problems);
    if (!problems.any()) {
        for (const std::string& problem : crossCheck(loaded.config)) problems.add(problem);
    }
    if (problems.any()) throw std::runtime_error(problems.message(source));
    return loaded;
}

} // namespace config_schema
