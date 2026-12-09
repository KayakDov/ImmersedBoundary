/**
 * @file FileActions.cu
 * @ingroup cfd_solver
 * @brief Implementation of carryOutWhatTheFileSays().
 */

#include "FileActions.h"

#include <cstdio>
#include <exception>
#include <stdexcept>

#include "CfdSimulation.h"
#include "ConfigCommands.h"
#include "LargestGrid.h"
#include "MachineResources.h"
#include "ResourceEstimate.h"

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
 * @brief Does what the configuration says to do with the file that gave it.
 * @param loaded The configuration and the settings the file gave.
 * @param path The configuration file.
 */
void carryOut(const config_schema::LoadedConfig& loaded, const std::string& path) {
    switch (loaded.config.whatToDo) {
        case WhatToDo::Run:
            runSimulation(loaded.config);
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

int carryOutWhatTheFileSays(const std::string& path) {
    config_schema::LoadedConfig loaded;
    try {
        loaded = config_schema::loadConfigFile(path);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Config error: %s\n", error.what());
        return 1;
    }
    try {
        carryOut(loaded, path);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Simulation error: %s\n", error.what());
        return 2;
    }
    return 0;
}
