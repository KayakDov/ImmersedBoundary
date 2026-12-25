/**
 * @file SeveralRuns.cpp
 * @ingroup cfd_solver
 * @brief Implementation of SeveralRuns.h.
 */

#include "SeveralRuns.h"

#include <stdexcept>

#include "../config/PlainText.h"
#include "../config/SimulationConfigSchema.h"
#include "../setup/StartingFields.h"
#include "RunAtTheSameTime.h"
#include "RunWords.h"

namespace several_runs {

namespace {

/// @return "Run 3 of 10", for the run that the configuration is.
std::string nameOfTheRun(const SimulationConfig& config) {
    const std::string name = run_words::nameOf(config);
    return "R" + name.substr(1);
}

/// @return "physics.grashof = 3, physics.hartmann = 200" followed by a semicolon and a space, for a run of a file with ranges; nothing for any other.
std::string constantsOfTheRun(const SimulationConfig& config) {
    return config.sweep.axes().empty() ? "" : config.sweep.describePoint((size_t)config.sweepPoint - 1) + "; ";
}

/// @return What the program says of where the starting values of the run that the configuration is come from.
std::string whereTheStartComesFrom(const SimulationConfig& config) {
    if (starting_fields::startsAtRandom(config)) return "its random starting values are drawn with the seed " + starting_fields::seedOfTheRunText(config) + ".";
    return "no starting value is random, so it starts from the same state as the other runs.";
}

/// @return What the sentence on the runs calls the runs that differ only in their seeds: "run", or "start" for those at a point of a file with ranges.
std::string kindOfRunThatDiffersByTheSeed(const SimulationConfig& config) { return config.sweep.axes().empty() ? "run" : "start"; }

/// @return The seeds of the first and the last of the runs, as the sentence says them.
std::string seedsOfTheFirstAndTheLast(const SimulationConfig& config) {
    const std::string kind = kindOfRunThatDiffersByTheSeed(config);
    return ": " + std::string(config.sweep.axes().empty() ? "" : "at each point, ") + kind + " n draws its random starting values with the seed initial.random_seed + n - 1, which is " +
           starting_fields::seedOfTheRunText(configOfRun(config, 1)) + " for the first " + kind + " and " +
           starting_fields::seedOfTheRunText(configOfRun(config, config.numberOfRuns)) + " for the last.";
}

/// @return What the sentence on the runs of a file with ranges and one run at each point says of how they differ: in their constants, and in no seed.
std::string howTheRunsOfAFileWithOneStartDiffer(const SimulationConfig& config) {
    if (!starting_fields::startsAtRandom(config)) return ".";
    return ": every run draws its random starting values with the seed " + starting_fields::seedOfTheRunText(config) + ", so they differ in their constants only.";
}

/// @return The ranges that the runs are made over, each with its values, after the words that say how the runs go; nothing for a file with no range.
std::string theRanges(const SimulationConfig& config) {
    return config.sweep.axes().empty() ? "" : ", over " + config.sweep.describeAxes();
}

/// @return What the sentence on the runs says of how they differ, with the punctuation that joins it to the rest.
std::string howTheRunsDiffer(const SimulationConfig& config) {
    if (config.numberOfRuns == 1) return howTheRunsOfAFileWithOneStartDiffer(config);
    if (starting_fields::startsAtRandom(config)) return seedsOfTheFirstAndTheLast(config);
    if (config.sweep.axes().empty()) return ", but no starting value is random, so every run starts from the same state.";
    return ", but no starting value is random, so the runs at a point start from the same state, and differ only between points.";
}

/// @return The parts that tell the runs of a file apart in the list of the folders: the constants of its point and its start, where the file has ranges, and its seed where its starting
/// values are random.
std::vector<std::string> whatTellsTheRunApart(const SimulationConfig& run) {
    std::vector<std::string> parts;
    if (!run.sweep.axes().empty()) parts.push_back(run.sweep.describePoint((size_t)run.sweepPoint - 1));
    if (!run.sweep.axes().empty() && run.numberOfRuns > 1) parts.push_back("start " + std::to_string(run.runNumber));
    if (starting_fields::startsAtRandom(run)) parts.push_back("seed " + starting_fields::seedOfTheRunText(run));
    return parts;
}

/// @return What tells the run apart, in brackets and after a space; nothing if nothing does.
std::string tellingTheRunApart(const SimulationConfig& run) {
    const std::vector<std::string> parts = whatTellsTheRunApart(run);
    return parts.empty() ? "" : " (" + plain_text::joinedBy(parts, "; ") + ")";
}

/// @return The line of the list of folders that says which folder holds the run that the configuration is.
std::string lineOfTheFolder(const SimulationConfig& run, const std::filesystem::path& folder) {
    return "  run " + std::to_string(run.overallRunNumber()) + tellingTheRunApart(run) + ": " + folder.lexically_normal().string() + "\n";
}

/// @throws std::out_of_range if `runNumber` is not the number of one of the runs that the file asks for.
void requireRunOfTheFile(const SimulationConfig& config, int runNumber) {
    if (runNumber < 1 || (size_t)runNumber > config.totalRuns())
        throw std::out_of_range("run " + std::to_string(runNumber) + " is not one of the " + std::to_string(config.totalRuns()) + " runs of the file");
}

/// @throws std::invalid_argument if the file asks for fewer than one run at each point.
void requireRuns(const SimulationConfig& config) {
    if (config.numberOfRuns < 1) throw std::invalid_argument("the number of runs in program.what_to_do_with_this_file is " + std::to_string(config.numberOfRuns) + ", and must be at least 1");
}

/// @brief Does `carry` for run `runNumber`; a failure of one of several runs says which run failed.
void carryOutRun(const SimulationConfig& config, int runNumber, const std::function<void(const SimulationConfig&)>& carry) {
    try {
        carry(configOfRun(config, runNumber));
    } catch (const std::exception& error) {
        if (config.totalRuns() == 1) throw;
        throw std::runtime_error("run " + std::to_string(runNumber) + " of " + std::to_string(config.totalRuns()) + " failed: " + error.what());
    }
}

} // namespace

SimulationConfig configOfRun(const SimulationConfig& config, int runNumber) {
    requireRunOfTheFile(config, runNumber);
    const size_t index = (size_t)runNumber - 1, starts = (size_t)config.numberOfRuns;
    SimulationConfig run = config_schema::atSweepPoint(config, index / starts);
    run.runNumber = (int)(index % starts) + 1;
    return run;
}

std::string headerOf(const SimulationConfig& config) {
    if (config.totalRuns() <= 1) return "";
    return "\n" + nameOfTheRun(config) + ": " + constantsOfTheRun(config) + whereTheStartComesFrom(config) + "\n";
}

std::string listFolders(const SimulationConfig& config, const std::vector<std::filesystem::path>& folders) {
    if (config.totalRuns() <= 1) return "";
    std::string text = "\nThe " + std::to_string(config.totalRuns()) + " runs, and the folders that hold their files:\n";
    for (size_t index = 0; index < folders.size(); ++index) text += lineOfTheFolder(configOfRun(config, (int)index + 1), folders[index]);
    return text;
}

std::string noteOnTheRuns(const SimulationConfig& config) {
    if (config.totalRuns() <= 1) return "";
    return "The file asks for " + run_words::describe(run_words::askedBy(config)) + theRanges(config) + howTheRunsDiffer(config);
}

void forEachRun(const SimulationConfig& config, const std::function<void(const SimulationConfig&)>& carry) {
    requireRuns(config);
    for (size_t runNumber = 1; runNumber <= config.totalRuns(); ++runNumber) carryOutRun(config, (int)runNumber, carry);
}

void forEachRunOnWorkers(const SimulationConfig& config, const std::vector<int>& gpus, const std::function<void(const SimulationConfig&)>& carry) {
    requireRuns(config);
    run_at_the_same_time::runJobsOnWorkers(config.totalRuns(), gpus.size(), [&](size_t worker, size_t job) {
        carryOutRun(config, (int)job + 1, [&](const SimulationConfig& run) { carry(run.withEveryFieldOn(gpus[worker])); });
    });
}

} // namespace several_runs
