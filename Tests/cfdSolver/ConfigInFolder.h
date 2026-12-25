#ifndef CFDSOLVER_TESTS_CONFIGINFOLDER_H
#define CFDSOLVER_TESTS_CONFIGINFOLDER_H

/**
 * @file ConfigInFolder.h
 * @brief The configurations that the tests of whole runs load from the text of a file.
 */

#include <string>
#include <utility>

#include "config/SimulationConfig.h"

namespace cfd_configs {

/**
 * @param folder Where a run of the configuration writes its files. A file cannot say where, so the test says it here.
 * @param text The text of a configuration file.
 * @return The configuration that `text` says, loaded the way main loads a file, with its output folder set to `folder`.
 */
inline SimulationConfig configInFolder(const std::string& folder, const std::string& text) {
    SimulationConfig config = SimulationConfig::loadFromText(text, "the test");
    config.outputDirectory = folder;
    return config;
}

/**
 * @param text The text of a configuration file that gives no program section.
 * @param what What to give program.what_to_do_with_this_file: "run", "check_settings" or "find_largest_grid".
 * @return `text`, with a program section that gives the setting added at its start.
 */
inline std::string sayingToDo(std::string text, const std::string& what) {
    text.insert(text.find('{') + 1, "\n  \"program\": { \"what_to_do_with_this_file\": \"" + what + "\" },");
    return text;
}

/**
 * @param text The text of a configuration file whose program section begins with `"program": {`.
 * @param setting A setting of the program section as the file writes it, such as `"use_gpus": [0, 1]`.
 * @return `text`, with the setting added at the start of its program section.
 */
inline std::string withInProgramSection(std::string text, const std::string& setting) {
    const std::string begin = "\"program\": {";
    text.insert(text.find(begin) + begin.size(), " " + setting + ",");
    return text;
}

/**
 * @param text The text of a configuration file whose program section begins with `"program": {`.
 * @param runs How many runs to ask for, as earlier versions asked for them, in program.number_of_runs, which the loader reads as the number in brackets after the action.
 * @return `text`, with the setting added at the start of its program section.
 */
inline std::string askingForRuns(std::string text, int runs) { return withInProgramSection(std::move(text), "\"number_of_runs\": " + std::to_string(runs)); }

/**
 * @param text The text of a configuration file whose program section begins with `"program": {`.
 * @param gpus What to give program.gpu_of_each_run_at_the_same_time, which earlier versions gave the GPUs of the runs in and the loader reads as program.use_gpus, written as a list such as "[0, 1]".
 * @return `text`, with the setting added at the start of its program section.
 */
inline std::string runningAtTheSameTimeOn(std::string text, const std::string& gpus) { return withInProgramSection(std::move(text), "\"gpu_of_each_run_at_the_same_time\": " + gpus); }

}  // namespace cfd_configs

#endif  // CFDSOLVER_TESTS_CONFIGINFOLDER_H
