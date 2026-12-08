/**
 * @file ConfigCommands.cpp
 * @ingroup cfd_solver
 * @brief The command-line requests that print documentation, and the report that checking a configuration file gives.
 */

#include "ConfigCommands.h"

#include <cstdio>
#include <cstring>
#include <string>

#include "MachineResources.h"
#include "ResourceEstimate.h"
#include "SimulationConfigSchema.h"

namespace config_schema {

std::string usageText() {
    return "Usage:\n"
           "  cfdSolver <config.json>                  Does what the file says to do with it: runs the simulation, unless the file's\n"
           "                                           program.what_to_do_with_this_file asks for it to be checked or for a few steps to be timed.\n"
           "  cfdSolver --explain <word>               Documents every setting whose name, Fortran variable or summary contains the word.\n"
           "  cfdSolver --list-settings                Lists every setting with a one-line summary.\n"
           "  cfdSolver --reference-manual             Prints the reference manual of every setting, in Markdown.\n"
           "  cfdSolver --help                         Prints this list.\n"
           "\n"
           "A complete configuration to start from, with a comment on every line, is in the exampleConfigs folder of cfdSolver's source:\n" +
           exampleFileName(ExampleFor::OneGpu) + " for a computer with one GPU, " + exampleFileName(ExampleFor::TwoGpus) + " for one with two.\n";
}

int runConfigCommand(int argc, char** argv) {
    if (argc < 2 || std::strncmp(argv[1], "--", 2) != 0) return -1;
    const std::string command = argv[1];
    if (command == "--help") {
        std::fputs(usageText().c_str(), stdout);
        return 0;
    }
    if (command == "--list-settings" && argc == 2) {
        std::fputs(renderSettingList().c_str(), stdout);
        return 0;
    }
    if (command == "--reference-manual" && argc == 2) {
        std::fputs(renderReferenceMarkdown().c_str(), stdout);
        return 0;
    }
    if (command == "--explain" && argc == 3) {
        std::fputs(renderSearch(argv[2]).c_str(), stdout);
        return 0;
    }
    std::fprintf(stderr, "Unrecognized or incomplete request \"%s\".\n%s", command.c_str(), usageText().c_str());
    return 1;
}

std::string checkReport(const LoadedConfig& loaded, const std::string& path) {
    return path + " is a valid configuration. Every setting, with where its value came from:\n" + renderResolvedSettings(loaded) +
           resource_estimate::render(resource_estimate::estimate(loaded.config), resource_estimate::readMachineResources(loaded.config));
}

} // namespace config_schema
