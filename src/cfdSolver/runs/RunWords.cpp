/**
 * @file RunWords.cpp
 * @ingroup cfd_solver
 * @brief Implementation of RunWords.h.
 */

#include "RunWords.h"

#include "../config/PlainText.h"

namespace run_words {

namespace {

/// @return "point 2 of 4, start 3 of 5": which point of the sweep the run is at, and which of the runs at that point it is.
std::string pointAndStart(const SimulationConfig& config) {
    return "point " + std::to_string(config.sweepPoint) + " of " + std::to_string(config.sweep.points()) + ", start " + std::to_string(config.runNumber) + " of " +
           std::to_string(config.numberOfRuns);
}

/// @return Whether the run is one of several at its point of a sweep, so that its number does not say which point and which start it is.
bool needsThePointAndStart(const SimulationConfig& config) { return !config.sweep.axes().empty() && config.numberOfRuns > 1; }

/// @return The number of runs, and where ranges make the file several points, how they are divided between them: "10 runs", or "225 runs, 5 at each of the 45 points of the ranges".
std::string countOf(const RunsAsked& asked) {
    const std::string all = std::to_string(asked.runs) + (asked.runs == 1 ? " run" : " runs");
    if (asked.points <= 1) return all;
    const std::string perPoint = asked.runsAtEachPoint == 1 ? "one" : std::to_string(asked.runsAtEachPoint);
    return all + ", " + perPoint + " at each of the " + std::to_string(asked.points) + " points of the ranges";
}

/// @return "GPU 0" or "GPUs 0 and 1", for the GPUs that the file makes its runs on.
std::string namesOfTheGpus(const std::vector<int>& gpus) {
    return std::string(gpus.size() == 1 ? "GPU " : "GPUs ") + plain_text::listedWithAnd(plain_text::numbersAsText(gpus));
}

/// @return How the runs go: one after the other, or at the same time on the GPUs that the file lists.
std::string howTheyGo(const RunsAsked& asked) {
    if (asked.gpus.empty()) return ", one after the other";
    if (asked.gpus.size() == 1) return ", one after the other, each on " + namesOfTheGpus(asked.gpus);
    return ", " + std::to_string(asked.gpus.size()) + " at a time, on " + namesOfTheGpus(asked.gpus);
}

/// @return The settings that say how many runs there are and how they go, in brackets and after a space.
std::string settingsThatSayIt(const RunsAsked& asked) {
    return asked.gpus.empty() ? " (program.what_to_do_with_this_file)" : std::string(" (program.what_to_do_with_this_file and ") + kUseGpusSetting + ")";
}

} // namespace

RunsAsked askedBy(const SimulationConfig& config) {
    return {config.totalRuns(), config.sweep.points(), config.numberOfRuns, config.gpuOfEachRunAtTheSameTime.value_or(std::vector<int>())};
}

std::string describe(const RunsAsked& asked) { return countOf(asked) + howTheyGo(asked) + settingsThatSayIt(asked); }

std::string nameOf(const SimulationConfig& config) {
    const std::string name = "run " + std::to_string(config.overallRunNumber()) + " of " + std::to_string(config.totalRuns());
    return needsThePointAndStart(config) ? name + " (" + pointAndStart(config) + ")" : name;
}

} // namespace run_words
