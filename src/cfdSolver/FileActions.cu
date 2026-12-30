/**
 * @file FileActions.cu
 * @ingroup cfd_solver
 * @brief Implementation of carryOutWhatTheFileSays().
 */

#include "FileActions.h"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "CfdSimulation.h"
#include "config/ConfigCommands.h"
#include "config/PlainText.h"
#include "config/SimulationConfigSchema.h"
#include "deviceArrays/headers/Support/GpuSystem.h"
#include "lyapunov/CfdLyapunov.h"
#include "lyapunov/LyapunovProgressFile.h"
#include "resources/LargestGrid.h"
#include "resources/MachineResources.h"
#include "resources/ResourceEstimate.h"
#include "output/RunFolder.h"
#include "runs/ReadyForThreads.h"
#include "runs/SeveralRuns.h"

resource_estimate::SpeedPlan speedTrialPlan() { return {3, 3, 20, 10.0}; }

namespace {

/**
 * @brief Prints `text` as one piece, so that what runs that go at the same time print is not mixed inside a block; and does not return before it is printed.
 * @param text What to print; it need not end in a newline.
 */
void printWhole(const std::string& text) {
    static std::mutex terminal;
    const std::lock_guard<std::mutex> lock(terminal);
    std::fputs(text.c_str(), stdout);
    std::fflush(stdout);
}

/**
 * @brief Tells the person that the simulation was not run, or the exponents not measured, and what to change to do it. A file that says to check its settings is easily left like that.
 * @param config The configuration, which says whether the file measures the Lyapunov exponents.
 * @param what The value of program.what_to_do_with_this_file that the file has.
 */
void sayTheSimulationWasNotRun(const SimulationConfig& config, const char* what) {
    const bool measures = config.measuresLyapunovExponents();
    std::printf("\n%s: program.what_to_do_with_this_file is \"%s\" in this file. Set it to \"run\" to %s.\n",
                measures ? "The Lyapunov exponents were not measured" : "The simulation was not run", what, measures ? "measure them" : "run it");
}

/**
 * @param config The configuration that the file gave.
 * @return The configuration of the run that is rehearsed: the run as it is made, which for runs that go at the same time has every field on the GPU of the first of them, once this computer is
 * known to have every GPU that the file lists.
 * @throws std::runtime_error, which says what to change, if this computer lacks a GPU that the file lists.
 */
SimulationConfig rehearsedRun(const SimulationConfig& config) {
    if (!config.gpuOfEachRunAtTheSameTime) return config;
    resource_estimate::requireTheGpus(config);
    return config.withEveryFieldOn(config.gpuOfEachRunAtTheSameTime->front());
}

/**
 * @param config The configuration of the run.
 * @return The rehearsal that the file asks for: of the measurement of the Lyapunov exponents, if the file gives their settings, and of the run otherwise.
 */
resource_estimate::SpeedMeasurement rehearsalOf(const SimulationConfig& config) {
    const SimulationConfig run = rehearsedRun(config);
    return config.measuresLyapunovExponents() ? measureLyapunovSpeed(run, speedTrialPlan()) : measureSpeed(run, speedTrialPlan());
}

/**
 * @brief Takes a few steps of the run, or of the measurement of the Lyapunov exponents, times them, and prints how long the whole of it takes.
 * @param path The configuration file, which the line that says what is being timed names.
 * @param config The run's configuration, which this computer can take steps of: whyItCannotBeTimed() says nothing.
 */
void printHowLongTheRunTakes(const std::string& path, const SimulationConfig& config) {
    printWhole("\nTiming a few steps of " + path + " on this computer. Nothing is written.\n");
    const resource_estimate::SpeedMeasurement measurement = rehearsalOf(config);
    printWhole(resource_estimate::renderSpeed(measurement, resource_estimate::estimate(config), config));
}

/**
 * @brief Says that the steps were not timed, and why.
 * @param why What stops this computer from taking the steps, as whyItCannotBeTimed() says it.
 */
void printThatItWasNotTimed(const std::string& why) {
    printWhole("\n" + config_schema::wrapText("Not timed: this computer cannot take a few steps of this file as it stands. " + why, 100, "") + "\n");
}

/**
 * @brief Times a few steps of the run or measurement, if this computer can take them, and prints how long the whole of it takes; if it cannot, says why not.
 * @param path The configuration file.
 * @param config The run's configuration.
 */
void printHowLongTheRunTakesIfItCanBeTimed(const std::string& path, const SimulationConfig& config) {
    const std::string why = resource_estimate::whyItCannotBeTimed(config);
    if (why.empty()) printHowLongTheRunTakes(path, config);
    else printThatItWasNotTimed(why);
}

/// @return Where the progress of the measurement of `run` is written: the file in the folder that the run was made to write into.
std::filesystem::path progressFileOf(const SimulationConfig& run) { return std::filesystem::path(run.outputDirectory) / lyapunov_progress::kFileName; }

/**
 * @brief Measures the Lyapunov exponents of `run` and writes how the measurement goes into its progress file as it goes, and the result as the last line.
 * @param run The configuration of the run, which writes into its own folder, and whose lyapunov settings say what to measure.
 * @param plan What to measure.
 * @return What was found.
 * @throws std::runtime_error if the progress file cannot be made, or the measurement fails.
 */
LyapunovResult measureWritingTheProgress(const SimulationConfig& run, const LyapunovPlan& plan) {
    lyapunov_progress::ProgressFile file(progressFileOf(run), plan, run.timeStep, (size_t)run.lyapunovProgressEvery, plain_text::trimmed(several_runs::headerOf(run)));
    const LyapunovResult result = measureLyapunov(run, plan, file.listener());
    file.finished(result);
    return result;
}

/// @return What the program says of what it prints while the measurement of `run` goes: where the progress is written and how often, if it is, and that nothing else is printed.
std::string whatIsToldWhileMeasuring(const SimulationConfig& run) {
    if (!run.writesLyapunovProgress()) return tellingWhileMeasuring("", 0);
    return tellingWhileMeasuring(progressFileOf(run).lexically_normal().string(), (size_t)run.lyapunovProgressEvery);
}

/**
 * @brief Says what the measurement of the Lyapunov exponents takes, makes it for one run, and prints what it found; writes the progress too if the configuration asks for it.
 * @param path The configuration file, which the first line of the report names.
 * @param run The configuration of the run, whose lyapunov settings say what to measure; if it asks for the progress to be written, its output directory is the folder that holds the file.
 * @param plan What to measure.
 * @return What was found.
 * @throws std::invalid_argument if the fields are on more than one GPU.
 */
LyapunovResult measureAndPrintTheExponents(const std::string& path, const SimulationConfig& run, const LyapunovPlan& plan) {
    printWhole(announceLyapunov(plan, run.lyapunov.engines()) + announceStartUp(run) + whatIsToldWhileMeasuring(run));
    const LyapunovResult result = run.writesLyapunovProgress() ? measureWritingTheProgress(run, plan) : measureLyapunov(run, plan);
    printWhole(renderLyapunov(result, plan, run, path));
    return result;
}

/**
 * @brief Does `carry` for each run that the file asks for at the same time on the GPUs that it lists, after making those GPUs ready for threads.
 * @param config The configuration that the file gave, which lists the GPUs of the runs.
 * @param carry What to do for one run, given the configuration of the run, which has every field on the GPU that makes it.
 * @throws std::runtime_error, which says what to change, if this computer lacks a GPU that the file lists.
 */
void forEachRunAtTheSameTime(const SimulationConfig& config, const std::function<void(const SimulationConfig&)>& carry) {
    resource_estimate::requireTheGpus(config);
    ready_for_threads::makeEachReady(*config.gpuOfEachRunAtTheSameTime);
    several_runs::forEachRunOnWorkers(config, *config.gpuOfEachRunAtTheSameTime, carry);
}

/// @return What to do for one run: print the line that says which run it is, then do `carry` for it.
std::function<void(const SimulationConfig&)> announcing(const std::function<void(const SimulationConfig&)>& carry) {
    return [carry](const SimulationConfig& run) { printWhole(several_runs::headerOf(run)); carry(run); };
}

/**
 * @brief Does `carry` for each run that the file asks for, after printing the line that says which run it is: in turn, or at the same time on the GPUs that the file lists.
 * @param config The configuration that the file gave.
 * @param carry What to do for one run, given the configuration of the run.
 */
void forEachRunAnnounced(const SimulationConfig& config, const std::function<void(const SimulationConfig&)>& carry) {
    const std::function<void(const SimulationConfig&)> announced = announcing(carry);
    if (config.gpuOfEachRunAtTheSameTime) forEachRunAtTheSameTime(config, announced);
    else several_runs::forEachRun(config, announced);
}

/**
 * @brief Measures the Lyapunov exponents once for each run that the file asks for, one after the other or at the same time on several GPUs, and prints what each run found and, for several
 * runs, the exponents and the dimension over all of them, and at each point of the ranges. Nothing is written.
 * @param path The configuration file, which the first line of the report names.
 * @param config The configuration, whose lyapunov settings say what to measure.
 * @throws std::invalid_argument if the settings do not make a plan, or the fields are on more than one GPU.
 */
void printTheLyapunovExponents(const std::string& path, const SimulationConfig& config) {
    const LyapunovPlan plan = LyapunovPlan::from(config.lyapunov);
    std::vector<LyapunovResult> results(config.totalRuns());
    forEachRunAnnounced(config, [&](const SimulationConfig& run) { results[run.overallRunNumber() - 1] = measureAndPrintTheExponents(path, run, plan); });
    if (results.size() > 1) printWhole(renderLyapunovRuns(results, config, path));
}

/// @brief What is done for one run, or measurement, once it has its folder: given the configuration of the run, which writes into the folder.
using MakeInItsFolder = std::function<void(const SimulationConfig&)>;

/**
 * @brief Keeps a copy of the configuration file in the run's folder, says where the files go, and makes the run, or the measurement, into that folder.
 * @param folder The run's folder, which is new.
 * @param nameOfCopy What to call the copy: the name of the configuration file.
 * @param textOfFile What the configuration file held.
 * @param run The configuration of the run, which this makes write into `folder`.
 * @param make What to do for the run once its folder has its copy of the file.
 */
void makeInto(const std::filesystem::path& folder, const std::string& nameOfCopy, const std::string& textOfFile, SimulationConfig run, const MakeInItsFolder& make) {
    run_folder::keepCopyOfConfig(folder, nameOfCopy, textOfFile);
    std::printf("This run's files go into %s, with a copy of %s.\n", folder.lexically_normal().string().c_str(), nameOfCopy.c_str());
    run.outputDirectory = folder.string();
    make(run);
}

/**
 * @brief Makes the run into `folder`. If the run fails before it writes anything, the folder is taken away again.
 * @param folder The run's folder, which is new.
 * @param nameOfCopy What to call the copy of the configuration file: the name of the file.
 * @param textOfFile What the configuration file held.
 * @param run The configuration of the run.
 * @param make What to do for the run once its folder has its copy of the file.
 */
void makeIntoOrTakeTheFolderAway(const std::filesystem::path& folder, const std::string& nameOfCopy, const std::string& textOfFile, const SimulationConfig& run, const MakeInItsFolder& make) {
    try {
        makeInto(folder, nameOfCopy, textOfFile, run, make);
    } catch (...) {
        run_folder::removeIfTheRunNeverBegan(folder, nameOfCopy);
        throw;
    }
}

/**
 * @brief Makes the run in a new folder of its own, made in the configuration's output directory.
 * @param run The configuration of the run.
 * @param textOfFile What the configuration file held, which the copy in the run's folder keeps.
 * @param path The configuration file, which the copy in the run's folder is named after.
 * @param number The number that the folder is meant to have: output_<number>.
 * @param make What to do for the run once its folder has its copy of the file.
 * @return The run's folder.
 */
std::filesystem::path makeInANewFolder(const SimulationConfig& run, const std::string& textOfFile, const std::string& path, int number, const MakeInItsFolder& make) {
    const std::filesystem::path folder = run_folder::makeNumbered(run.outputDirectory, number);
    makeIntoOrTakeTheFolderAway(folder, std::filesystem::path(path).filename().string(), textOfFile, run, make);
    return folder;
}

/**
 * @param taken The largest number among the folders that are in the output directory when the runs begin.
 * @param run The configuration of a run.
 * @return The number of the run's folder: the runs follow the folders that are there, so that run n is in the folder that is n more than `taken`, whichever of runs that go at the same time
 * begins first. The largest number that a folder can have if that is too large.
 */
int folderNumberOf(int taken, const SimulationConfig& run) {
    return (int)std::min<long long>(std::numeric_limits<int>::max(), (long long)taken + (long long)run.overallRunNumber());
}

/**
 * @brief Makes the runs that the file asks for, or the measurements, one after the other or at the same time on several GPUs, each in a new folder of its own, and for several says at the end
 * which folder holds which.
 * @param loaded The configuration and the text of the file that gave it.
 * @param path The configuration file.
 * @param make What to do for each run once its folder has its copy of the file.
 */
void makeInTheirFolders(const config_schema::LoadedConfig& loaded, const std::string& path, const MakeInItsFolder& make) {
    std::vector<std::filesystem::path> folders(loaded.config.totalRuns());
    const int taken = run_folder::largestNumberIn(loaded.config.outputDirectory);
    forEachRunAnnounced(loaded.config, [&](const SimulationConfig& run) {
        folders[run.overallRunNumber() - 1] = makeInANewFolder(run, loaded.text, path, folderNumberOf(taken, run), make);
    });
    printWhole(several_runs::listFolders(loaded.config, folders));
}

/**
 * @brief Makes the runs that the file asks for, each in a new folder of its own.
 * @param loaded The configuration and the text of the file that gave it.
 * @param path The configuration file.
 */
void runTheRuns(const config_schema::LoadedConfig& loaded, const std::string& path) {
    makeInTheirFolders(loaded, path, [](const SimulationConfig& run) { runSimulation(run); });
}

/**
 * @brief Measures the Lyapunov exponents once for each run that the file asks for, each in a new folder of its own that holds the progress of the measurement, and prints what each found and,
 * for several, the exponents and the dimension over all of them.
 * @param loaded The configuration and the text of the file that gave it, which asks for the progress to be written.
 * @param path The configuration file.
 * @throws std::invalid_argument if the settings do not make a plan, or the fields are on more than one GPU.
 */
void measureTheExponentsInTheirFolders(const config_schema::LoadedConfig& loaded, const std::string& path) {
    const LyapunovPlan plan = LyapunovPlan::from(loaded.config.lyapunov);
    std::vector<LyapunovResult> results(loaded.config.totalRuns());
    makeInTheirFolders(loaded, path, [&](const SimulationConfig& run) { results[run.overallRunNumber() - 1] = measureAndPrintTheExponents(path, run, plan); });
    if (results.size() > 1) printWhole(renderLyapunovRuns(results, loaded.config, path));
}

/**
 * @brief Measures the exponents in place of a run: into folders of their own that hold their progress, if the file asks for it, and otherwise without writing anything.
 * @param loaded The configuration and the text of the file that gave it, which gives the settings of lyapunov_exponents.
 * @param path The configuration file.
 */
void measureTheExponents(const config_schema::LoadedConfig& loaded, const std::string& path) {
    if (loaded.config.writesLyapunovProgress()) measureTheExponentsInTheirFolders(loaded, path);
    else printTheLyapunovExponents(path, loaded.config);
}

/**
 * @brief Makes the runs that the file asks for, or, if it gives the settings of lyapunov_exponents, measures the exponents in place of them.
 * @param loaded The configuration and the text of the file that gave it.
 * @param path The configuration file.
 */
void runOrMeasure(const config_schema::LoadedConfig& loaded, const std::string& path) {
    if (loaded.config.measuresLyapunovExponents()) measureTheExponents(loaded, path);
    else runTheRuns(loaded, path);
}

/**
 * @brief Prints what checking the settings found: every setting, and what the run needs; then, if this computer can take a few steps of the run, how long the run takes, and if not,
 * why not; and says that the simulation was not run.
 * @param loaded The configuration and the settings the file gave, which have no mistake.
 * @param path The configuration file.
 */
void printTheCheck(const config_schema::LoadedConfig& loaded, const std::string& path) {
    printWhole(config_schema::checkReport(loaded, path));
    printHowLongTheRunTakesIfItCanBeTimed(path, loaded.config);
    sayTheSimulationWasNotRun(loaded.config, "check_settings");
}

/**
 * @brief Prints the largest grid that this computer can hold with the configuration's other settings, and says that the simulation was not run.
 * @param config The configuration that the file gave.
 */
void printTheLargestGrid(const SimulationConfig& config) {
    printWhole(resource_estimate::renderLargestGrid(config, resource_estimate::readMachineResources(config)));
    sayTheSimulationWasNotRun(config, "find_largest_grid");
}

/**
 * @brief Does what the configuration says to do with the file that gave it.
 * @param loaded The configuration and the settings the file gave.
 * @param path The configuration file.
 */
void carryOut(const config_schema::LoadedConfig& loaded, const std::string& path) {
    switch (loaded.config.whatToDo) {
        case WhatToDo::Run: return runOrMeasure(loaded, path);
        case WhatToDo::CheckSettings: return printTheCheck(loaded, path);
        case WhatToDo::FindLargestGrid: return printTheLargestGrid(loaded.config);
    }
    throw std::logic_error("carryOut: program.what_to_do_with_this_file is not a value that this program knows");
}

/// @return What went wrong, if `work` throws; nothing, if it finishes.
std::optional<std::string> failureOf(const std::function<void()>& work) {
    try {
        work();
    } catch (const std::exception& error) {
        return error.what();
    }
    return std::nullopt;
}

/**
 * @brief Does `work`, and if it throws, says so on stderr as "<kind>: <what went wrong>".
 * @param kind What to call the failure: "Config error" or "Simulation error".
 * @param exitCode What to return if `work` throws.
 * @param work What to do.
 * @return 0 if `work` finished, `exitCode` if it threw.
 */
int reportingFailureOf(const char* kind, int exitCode, const std::function<void()>& work) {
    const std::optional<std::string> problem = failureOf(work);
    if (problem) std::fprintf(stderr, "%s: %s\n", kind, problem->c_str());
    return problem ? exitCode : 0;
}

/**
 * @brief Reads a configuration file, once, and does `action` with what it says. A failure is reported on stderr: a file that cannot be read or has a mistake as "Config error: ...", and a failure
 * of the action as "Simulation error: ...".
 * @param path The configuration file.
 * @param action What to do with the configuration, and the text of the file that gave it, once the file is read.
 * @return 0 on success, 1 if the file cannot be read or has a mistake, 2 if the action fails.
 */
int doWithConfigFile(const std::string& path, const std::function<void(config_schema::LoadedConfig&)>& action) {
    config_schema::LoadedConfig loaded;
    const int unread = reportingFailureOf("Config error", 1, [&] { loaded = config_schema::loadConfigFile(path); });
    return unread != 0 ? unread : reportingFailureOf("Simulation error", 2, [&] { action(loaded); });
}

} // namespace

int checkForAGpu() {
    return reportingFailureOf("GPU error", 3, [] { GpuSystem::instance(); });
}

int carryOutWhatTheFileSays(const std::string& path, const std::string& whereTheRunFolderGoes) {
    const int gpuStatus = checkForAGpu();
    return gpuStatus != 0 ? gpuStatus : doWithConfigFile(path, [&](config_schema::LoadedConfig& loaded) {
        loaded.config.outputDirectory = whereTheRunFolderGoes;
        carryOut(loaded, path);
    });
}
