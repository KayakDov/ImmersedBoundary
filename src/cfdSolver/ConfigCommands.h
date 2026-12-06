/**
 * @file ConfigCommands.h
 * @ingroup cfd_solver
 * @brief The command-line requests that concern the configuration file and nothing else.
 */

#ifndef CFDSOLVER_CONFIGCOMMANDS_H
#define CFDSOLVER_CONFIGCOMMANDS_H

#include <string>

namespace config_schema {

/// @return The program's usage text.
std::string usageText();

/**
 * @brief Carries out a request that needs no GPU: checking a file, explaining a setting, listing the settings,
 * printing the default configuration for one GPU or for two, or printing the reference manual.
 * @param argc Argument count, as main receives it.
 * @param argv Arguments, as main receives them.
 * @return The exit status if argv names such a request, or -1 if the program should run a simulation.
 */
int runConfigCommand(int argc, char** argv);

} // namespace config_schema

#endif //CFDSOLVER_CONFIGCOMMANDS_H
