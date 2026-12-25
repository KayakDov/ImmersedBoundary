/**
 * @file main.cu
 * @ingroup cfd_solver
 * @brief The cfdSolver program.
 */

#include <cstdio>

#include "config/ConfigCommands.h"
#include "FileActions.h"

/**
 * @brief Does what the configuration file named on the command line says to do with it: runs the simulation, in a new folder output_<i> in the folder the program is started from, checks the file,
 * times a few steps, says the largest grid that fits, or measures the Lyapunov exponents. Or prints documentation.
 * @param argc Argument count.
 * @param argv argv[1] is the path of the JSON configuration, or a request for documentation (--help, --explain, --list-settings or --reference-manual); see
 * FileActions.h and ConfigCommands.h.
 * @return 0 on success, 1 on a usage or configuration error, 2 if the simulation fails, 3 if this computer has no GPU that CUDA can use. Documentation and usage need no GPU.
 */
int main(int argc, char** argv) {
    const int handled = config_schema::runConfigCommand(argc, argv);
    if (handled >= 0) return handled;
    if (argc != 2) {
        std::fputs(config_schema::usageText().c_str(), stderr);
        return 1;
    }
    return carryOutWhatTheFileSays(argv[1], ".");
}
