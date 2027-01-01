/**
 * @file OldRunSettings.cpp
 * @ingroup cfd_solver
 * @brief Implementation of OldRunSettings.h.
 */

#include "OldRunSettings.h"

#include <cmath>
#include <limits>
#include <utility>

#include "../PlainText.h"
#include "../SimulationConfigSchema.h"
#include "EarlierFile.h"

namespace backward_compatible {

using config_schema::ChoiceOption;
using config_schema::findSettingByPath;
using nlohmann::json;

namespace {

const std::string kProgram = "program";                         ///< The section of the settings that say what the file does.
const std::string kAction = "what_to_do_with_this_file";        ///< The setting that says it.
const std::string kRunCount = "number_of_runs";                 ///< The earlier setting that gave the number of runs.
const std::string kCheckSettings = "check_settings";            ///< The action that took the place of "check" and "measure_speed".
const std::string kUseGpus = "use_gpus";                        ///< The setting that took the place of both lists of GPUs.
const std::string kRunGpus = "gpu_of_each_run_at_the_same_time"; ///< The earlier list of the GPUs of the runs, in program.
const std::string kEngineSection = "lyapunov_exponents";        ///< The section of the earlier list of the GPUs of the engines.
const std::string kEngineGpus = "gpu_of_each_engine";           ///< The earlier list of the GPUs of the engines.

/// @return Whether `value` is a whole number of at least 1 that an int holds.
bool isARunCount(const json& value) {
    if (!value.is_number()) return false;
    const double number = value.get<double>();
    return number >= 1 && number <= std::numeric_limits<int>::max() && number == std::floor(number);
}

/// @return Whether `typed`, the text of program.what_to_do_with_this_file, begins with the name of an action that "check_settings" took the place of, "check" or "measure_speed", however its letters are cased.
bool namesAnEarlierCheck(const std::string& typed) {
    const std::string name = plain_text::lowerCase(config_schema::nameBeforeTheBrackets(typed));
    return name == "check" || name == "measure_speed";
}

/// @return `typed`, whose name is an earlier action, with the name of "check_settings" in its place and what follows the name, the brackets and what they hold, as it was.
std::string withTheNameOfCheckSettings(const std::string& typed) {
    const size_t brackets = typed.find('(');
    return kCheckSettings + (brackets == std::string::npos ? "" : typed.substr(brackets));
}

/// @return `action` followed by `count` in brackets.
std::string withTheCount(const std::string& action, int count) { return action + "(" + std::to_string(count) + ")"; }

/// @return Whether the action that `typed` names makes or rehearses runs, so that it takes a number of runs.
bool takesARunCount(const std::string& typed) {
    const ChoiceOption* option = findSettingByPath(pathOf(kProgram, kAction))->optionNamed(typed);
    return option && option->takesARunCount;
}

/// @return The sentence for a number of runs that is no whole number of at least 1.
std::string notARunCountSentence(const json& value) {
    return pathOf(kProgram, kRunCount) + " must be a whole number of at least 1, but the file gives " + value.dump() + ". It is now the number in brackets after " +
           pathOf(kProgram, kAction) + ", as in run(8).";
}

/// @return The sentence for a file that gives a number of runs in two ways.
std::string bothRunCountsSentence() {
    return "The file gives " + pathOf(kProgram, kRunCount) + " and also a number of runs in brackets after " + pathOf(kProgram, kAction) + ", which took its place. Give the number in brackets only.";
}

/// @return The sentence for a file that gives both earlier lists of GPUs.
std::string bothGpuListsSentence() {
    return "The file gives both " + pathOf(kProgram, kRunGpus) + " and " + pathOf(kEngineSection, kEngineGpus) + ", which are now one setting, " + pathOf(kProgram, kUseGpus) +
           ". It puts a run on each GPU, for several runs at the same time, or shares the paths of one measurement of the Lyapunov exponents between them. Give one list.";
}

/// @return The sentence for a file that gives program.use_gpus and also `earlier`, which it took the place of.
std::string earlierBesideUseGpusSentence(const std::string& earlier) {
    return "The file gives " + pathOf(kProgram, kUseGpus) + " and also " + earlier + ", which it took the place of. Give " + pathOf(kProgram, kUseGpus) + " only.";
}

/// @return The sentence for a file that gives a setting in `newSection`, where it is now, and also in `section`, where it was, which is the same setting.
std::string movedBesideItsNewPlaceSentence(const std::string& section, const std::string& newSection, const std::string& name) {
    return "The file gives " + pathOf(newSection, name) + " and also " + pathOf(section, name) + ", which is the same setting in the section that it was in before. Give " +
           pathOf(newSection, name) + " only.";
}

} // namespace

const std::vector<OldRunSettings::EarlierSwitch>& OldRunSettings::earlierSwitches() {
    static const std::vector<EarlierSwitch> table = {
        {"output", "write_serie_dat_and_history_dat", "write_serie_dat_and_history_dat_every_this_many_time_steps", "output", "write_serie_dat_and_history_dat_every_this_many_time_steps"},
        {"diagnostics", "print_conservation_checks_to_terminal", "conservation_check_every_this_many_time_steps", "output", "print_conservation_checks_to_terminal_every_this_many_time_steps"},
    };
    return table;
}

const std::vector<OldRunSettings::MovedSetting>& OldRunSettings::movedSettings() {
    static const std::vector<MovedSetting> table = {
        {"diagnostics", "output", "print_conservation_checks_to_terminal_every_this_many_time_steps"},
    };
    return table;
}

const std::vector<std::string>& OldRunSettings::retiredSections() {
    static const std::vector<std::string> sections = {"diagnostics"};
    return sections;
}

std::vector<std::string> OldRunSettings::translate() {
    const json given = root_;
    carryOverTheEarlierSettings();
    foundEarlierSettings_ = root_ != given;
    return problems_;
}

void OldRunSettings::carryOverTheEarlierSettings() {
    carryOverTheEarlierActions();
    carryOverTheNumberOfRuns();
    carryOverTheGpus();
    carryOverTheSwitchesAndTheMovedSettings();
}

void OldRunSettings::carryOverTheSwitchesAndTheMovedSettings() {
    for (const MovedSetting& moved : movedSettings()) carryOverTheMovedSetting(moved);
    for (const EarlierSwitch& earlier : earlierSwitches()) carryOverTheSwitch(earlier);
    dropTheRetiredSectionsThatAreEmpty();
}

void OldRunSettings::carryOverTheMovedSetting(const MovedSetting& moved) {
    if (!settingIn(root_, moved.section, moved.name)) return;
    const json value = takeSetting(moved.section, moved.name);
    if (!settingIn(root_, moved.newSection, moved.name)) putSetting(moved.newSection, moved.name, value);
    else problems_.push_back(movedBesideItsNewPlaceSentence(moved.section, moved.newSection, moved.name));
}

void OldRunSettings::dropTheRetiredSectionsThatAreEmpty() {
    for (const std::string& section : retiredSections()) {
        const json* found = sectionAt(root_, section);
        if (found && found->empty()) root_.erase(section);
    }
}

void OldRunSettings::carryOverTheEarlierActions() {
    json* action = settingIn(root_, kProgram, kAction);
    if (action && action->is_string() && namesAnEarlierCheck(action->get<std::string>())) *action = withTheNameOfCheckSettings(action->get<std::string>());
}

json OldRunSettings::takeSetting(const std::string& section, const std::string& name) {
    const json* found = settingIn(root_, section, name);
    const json value = found ? *found : json();
    removeSettingFrom(root_, section, name);
    return value;
}

void OldRunSettings::putSetting(const std::string& section, const std::string& name, const json& value) {
    if (json* where = sectionMadeIn(root_, section)) (*where)[name] = value;
}

void OldRunSettings::carryOverTheNumberOfRuns() {
    const json runs = takeSetting(kProgram, kRunCount);
    if (runs.is_null()) return;
    if (!isARunCount(runs)) problems_.push_back(notARunCountSentence(runs));
    else putTheRunCountAfterTheAction(static_cast<int>(runs.get<double>()));
}

void OldRunSettings::putTheRunCountAfterTheAction(int count) {
    if (count == 1) return;
    json* action = settingIn(root_, kProgram, kAction);
    if (!action) putSetting(kProgram, kAction, withTheCount("run", count));
    else if (action->is_string()) putTheCountAfterTheName(*action, count);
}

void OldRunSettings::putTheCountAfterTheName(json& action, int count) {
    const std::string typed = action.get<std::string>();
    if (typed.find('(') != std::string::npos) problems_.push_back(bothRunCountsSentence());
    else if (takesARunCount(typed)) action = withTheCount(typed, count);
}

void OldRunSettings::carryOverTheGpus() {
    const json runs = takeSetting(kProgram, kRunGpus);
    const json engines = takeSetting(kEngineSection, kEngineGpus);
    if (!runs.is_null() && !engines.is_null()) problems_.push_back(bothGpuListsSentence());
    else if (!runs.is_null()) putTheGpuList(runs, pathOf(kProgram, kRunGpus));
    else if (!engines.is_null()) putTheGpuList(engines, pathOf(kEngineSection, kEngineGpus));
}

void OldRunSettings::putTheGpuList(const json& list, const std::string& earlier) {
    const json* given = settingIn(root_, kProgram, kUseGpus);
    if (given && !given->is_null()) {
        problems_.push_back(earlierBesideUseGpusSentence(earlier));
        return;
    }
    putSetting(kProgram, kUseGpus, list);
    dropTheFieldPlacements();
}

void OldRunSettings::dropTheFieldPlacements() {
    for (const config_schema::Setting& setting : config_schema::allSettings())
        if (setting.name == config_schema::kFieldGpuSettingName) removeSettingFrom(root_, setting.section, setting.name);
}

void OldRunSettings::carryOverTheSwitch(const EarlierSwitch& earlier) {
    const json on = takeSetting(earlier.section, earlier.switchName);
    const json number = takeSetting(earlier.section, earlier.numberName);
    const json now = replacementFor(earlier, on, number);
    if (now.is_null()) return;
    if (!settingIn(root_, earlier.newSection, earlier.newName)) putSetting(earlier.newSection, earlier.newName, now);
    else problems_.push_back("The file gives " + pathOf(earlier.newSection, earlier.newName) + " and also a setting of earlier versions that it took the place of, " +
                             pathOf(earlier.section, earlier.switchName) + " or " + pathOf(earlier.section, earlier.numberName) + ". Give " + pathOf(earlier.newSection, earlier.newName) + " only.");
}

json OldRunSettings::replacementFor(const EarlierSwitch& earlier, const json& on, const json& number) {
    if (on.is_null()) return earlier.numberName == earlier.newName ? number : json();
    if (on.is_boolean()) return on.get<bool>() ? switchedOn(earlier, number) : json(false);
    noteNotASwitch(earlier, on);
    return json();
}

json OldRunSettings::switchedOn(const EarlierSwitch& earlier, const json& number) {
    if (!config_schema::readsAsFalse(number)) return number.is_null() ? json(1) : number;
    problems_.push_back(pathOf(earlier.section, earlier.switchName) + " is true and " + pathOf(earlier.section, earlier.numberName) + " is " + number.dump() + ", which contradict one another. Give " +
                        pathOf(earlier.newSection, earlier.newName) + " only.");
    return json();
}

void OldRunSettings::noteNotASwitch(const EarlierSwitch& earlier, const json& on) {
    problems_.push_back(pathOf(earlier.section, earlier.switchName) + " must be true or false, but the file gives " + on.dump() + ". It is now part of " + pathOf(earlier.newSection, earlier.newName) +
                        ", which is false or a whole number of at least 1.");
}

} // namespace backward_compatible
