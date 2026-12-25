/**
 * @file ConfigCommands.h
 * @ingroup cfd_solver
 * @brief The command-line requests that print documentation, and the report that checking a configuration file gives.
 */

#ifndef CFDSOLVER_CONFIGCOMMANDS_H
#define CFDSOLVER_CONFIGCOMMANDS_H

#include <string>

#include "SimulationConfigSchema.h"

namespace config_schema {

/// @return The program's usage text.
std::string usageText();

/**
 * @brief Carries out a request that needs no GPU and no file: explaining a setting, listing the settings, printing the reference manual, or printing the usage.
 * @param argc Argument count, as main receives it.
 * @param argv Arguments, as main receives them.
 * @return The exit status if argv names such a request, or -1 if argv names a configuration file, which the program does what it says with.
 */
int runConfigCommand(int argc, char** argv);

/**
 * @brief The report that a file gets when it says "check_settings" (program.what_to_do_with_this_file), before the steps are timed.
 * @param loaded The configuration that the file gave.
 * @param path The file's path.
 * @return Every setting with its effective value and where the value came from, then what the run will need beside what this computer has, and, when the file asks for several runs,
 * a paragraph on how they differ.
 */
std::string checkReport(const LoadedConfig& loaded, const std::string& path);

} // namespace config_schema

#endif //CFDSOLVER_CONFIGCOMMANDS_H
