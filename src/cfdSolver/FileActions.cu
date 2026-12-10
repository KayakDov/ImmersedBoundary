/**
 * @file FileActions.cu
 * @ingroup cfd_solver
 * @brief Implementation of carryOutWhatTheFileSays().
 */

#include "FileActions.h"

#include <cstdio>
#include <exception>
#include <filesystem>
#include <stdexcept>

#include "CfdSimulation.h"
#include "ConfigCommands.h"
#include "LargestGrid.h"
#include "MachineResources.h"
#include "ResourceEstimate.h"
#include "output/RunFolder.h"

resource_estimate::SpeedPlan speedTrialPlan() { return {3, 3, 20, 10.0}; }

namespace {

/**
 * @brief Tells the person that the simulation was not run, and what to change to run it. A file that says to check it, or to time a few steps, is easily left like that.
 * @param what The value of program.what_to_do_with_this_file that the file has.
 */
void sayTheSimulationWasNotRun(const char* what) {
    std::printf("\nThe simulation was not run: program.what_to_do_with_this_file is \"%s\" in this file. Set it to \"run\" to run it.\n", what);
}

/**
 * @brief Takes a few steps of the run, times them, and prints how long the run will take.
 * @param path The configuration file, which the first line names.
 * @param config The run's configuration.
 */
void printHowLongTheRunTakes(const std::string& path, const SimulationConfig& config) {
    std::printf("Timing a few steps of %s on this computer. Nothing is written.\n", path.c_str());
    std::fflush(stdout);
    const resource_estimate::SpeedMeasurement measurement = measureSpeed(config, speedTrialPlan());
    std::fputs(resource_estimate::renderSpeed(measurement, resource_estimate::estimate(config), config).c_str(), stdout);
}

/**
 * @brief Keeps a copy of the configuration file in the run's folder, says where the files go, and runs the simulation into that folder.
 * @param folder The run's folder, which is new.
 * @param nameOfCopy What to call the copy: the name of the configuration file.
 * @param loaded The configuration and the text of the file that gave it.
 */
void runInto(const std::filesystem::path& folder, const std::string& nameOfCopy, const config_schema::LoadedConfig& loaded) {
    run_folder::keepCopyOfConfig(folder, nameOfCopy, loaded.text);
    std::printf("This run's files go into %s, with a copy of %s.\n", folder.lexically_normal().string().c_str(), nameOfCopy.c_str());
    SimulationConfig config = loaded.config;
    config.outputDirectory = folder.string();
    runSimulation(config);
}

/**
 * @brief Runs the simulation in a new folder of its own, made in the configuration's output directory. If the run fails before it writes anything, the folder is taken away again.
 * @param loaded The configuration and the text of the file that gave it.
 * @param path The configuration file, which the copy in the run's folder is named after.
 */
void runInANewFolder(const config_schema::LoadedConfig& loaded, const std::string& path) {
    const std::filesystem::path folder = run_folder::makeNext(loaded.config.outputDirectory);
    const std::string nameOfCopy = std::filesystem::path(path).filename().string();
    try {
        runInto(folder, nameOfCopy, loaded);
    } catch (...) {
        run_folder::removeIfTheRunNeverBegan(folder, nameOfCopy);
        throw;
    }
}

/**
 * @brief Does what the configuration says to do with the file that gave it.
 * @param loaded The configuration and the settings the file gave.
 * @param path The configuration file.
 */
void carryOut(const config_schema::LoadedConfig& loaded, const std::string& path) {
    switch (loaded.config.whatToDo) {
        case WhatToDo::Run:
            runInANewFolder(loaded, path);
            return;
        case WhatToDo::Check:
            std::fputs(config_schema::checkReport(loaded, path).c_str(), stdout);
            sayTheSimulationWasNotRun("check");
            return;
        case WhatToDo::FindLargestGrid:
            std::fputs(resource_estimate::renderLargestGrid(loaded.config, resource_estimate::readMachineResources(loaded.config)).c_str(), stdout);
            sayTheSimulationWasNotRun("find_largest_grid");
            return;
        case WhatToDo::MeasureSpeed:
            printHowLongTheRunTakes(path, loaded.config);
            sayTheSimulationWasNotRun("measure_speed");
            return;
    }
    throw std::logic_error("carryOut: program.what_to_do_with_this_file is not one of run, check, measure_speed and find_largest_grid");
}

} // namespace

int carryOutWhatTheFileSays(const std::string& path, const std::string& whereTheRunFolderGoes) {
    config_schema::LoadedConfig loaded;
    try {
        loaded = config_schema::loadConfigFile(path);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Config error: %s\n", error.what());
        return 1;
    }
    loaded.config.outputDirectory = whereTheRunFolderGoes;
    try {
        carryOut(loaded, path);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Simulation error: %s\n", error.what());
        return 2;
    }
    return 0;
}
