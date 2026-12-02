/**
 * @file main.cu
 * @ingroup cfd_solver
 * @brief The cfdSolver program.
 */

#include <cstdio>
#include <exception>

#include "CfdSimulation.h"
#include "ConfigCommands.h"
#include "SpeedCommand.h"

/**
 * @brief Runs one simulation, or one of the requests that concern the configuration file only, or the request that times a few steps.
 * @param argc Argument count.
 * @param argv argv[1] is the path of the JSON configuration, or a request such as --check-config, --explain or --measure-speed; see
 * ConfigCommands.h, SpeedCommand.h, SimulationConfigSchema.h and `cfdSolver --example-config`.
 * @return 0 on success, 1 on a usage or configuration error, 2 if the simulation fails.
 */
int main(int argc, char** argv) {
    const int timed = runSpeedCommand(argc, argv);
    if (timed >= 0) return timed;
    const int handled = config_schema::runConfigCommand(argc, argv);
    if (handled >= 0) return handled;
    if (argc != 2) {
        std::fputs(config_schema::usageText().c_str(), stderr);
        return 1;
    }
    SimulationConfig config;
    try {
        config = SimulationConfig::loadFromFile(argv[1]);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Config error: %s\n", error.what());
        return 1;
    }
    try {
        runSimulation(config);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Simulation error: %s\n", error.what());
        return 2;
    }
    return 0;
}
