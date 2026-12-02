/**
 * @file SpeedCommand.cu
 * @ingroup cfd_solver
 * @brief Implementation of `cfdSolver --measure-speed`.
 */

#include "SpeedCommand.h"

#include <cstdio>
#include <cstring>
#include <exception>

#include "CfdSimulation.h"
#include "ConfigCommands.h"
#include "ResourceEstimate.h"

resource_estimate::SpeedPlan speedCommandPlan() { return {3, 3, 20, 10.0}; }

int runSpeedCommand(int argc, char** argv) {
    if (argc < 2 || std::strcmp(argv[1], "--measure-speed") != 0) return -1;
    if (argc != 3) {
        std::fprintf(stderr, "\"--measure-speed\" needs the configuration file and nothing more.\n%s", config_schema::usageText().c_str());
        return 1;
    }
    SimulationConfig config;
    try {
        config = SimulationConfig::loadFromFile(argv[2]);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Config error: %s\n", error.what());
        return 1;
    }
    std::printf("Timing a few steps of %s on this computer. Nothing is written.\n", argv[2]);
    std::fflush(stdout);
    try {
        const resource_estimate::SpeedMeasurement measurement = measureSpeed(config, speedCommandPlan());
        std::fputs(resource_estimate::renderSpeed(measurement, resource_estimate::estimate(config), config).c_str(), stdout);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Simulation error: %s\n", error.what());
        return 2;
    }
    return 0;
}
