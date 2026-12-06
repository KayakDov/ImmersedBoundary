/**
 * @file ConfigCommands.cpp
 * @ingroup cfd_solver
 * @brief The command-line requests that concern the configuration file and nothing else.
 */

#include "ConfigCommands.h"

#include <cstdio>
#include <cstring>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>

#include "MachineResources.h"
#include "ResourceEstimate.h"
#include "SimulationConfigSchema.h"

namespace config_schema {

std::string usageText() {
    return "Usage:\n"
           "  cfdSolver <config.json>                  Runs the simulation the file describes.\n"
           "  cfdSolver --check-config <config.json>   Checks the file, prints every setting's effective value and what the run will need\n"
           "                                           (GPU memory, disk space, time steps), and compares that with this computer; runs nothing.\n"
           "  cfdSolver --measure-speed <config.json>  Takes a few steps on this computer, times them and says how long the run takes;\n"
           "                                           writes nothing.\n"
           "  cfdSolver --explain <word>               Documents every setting whose name, Fortran variable or summary contains the word.\n"
           "  cfdSolver --list-settings                Lists every setting with a one-line summary.\n"
           "  cfdSolver --example-config one-gpu       Prints the default configuration for a computer with one GPU: a complete, commented file.\n"
           "  cfdSolver --example-config two-gpus      Prints the default configuration for a computer with two GPUs.\n"
           "  cfdSolver --reference-manual             Prints the reference manual of every setting, in Markdown.\n"
           "  cfdSolver --help                         Prints this list.\n";
}

namespace {

/**
 * @brief Prints the default configuration for the kind of computer that a word names.
 * @param word What was typed after `--example-config`.
 * @return Whether the word names a kind of computer; nothing is printed if it does not.
 */
bool printExampleFor(const std::string& word) {
    const std::optional<ExampleFor> machine = exampleForWord(word);
    if (machine) std::fputs(renderExampleConfig(*machine).c_str(), stdout);
    return machine.has_value();
}

} // namespace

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
    if (command == "--example-config" && argc == 3 && printExampleFor(argv[2])) return 0;
    if (command == "--reference-manual" && argc == 2) {
        std::fputs(renderReferenceMarkdown().c_str(), stdout);
        return 0;
    }
    if (command == "--explain" && argc == 3) {
        std::fputs(renderSearch(argv[2]).c_str(), stdout);
        return 0;
    }
    if (command == "--check-config" && argc == 3) {
        try {
            const std::string path = argv[2];
            std::FILE* file = std::fopen(path.c_str(), "rb");
            if (!file) throw std::runtime_error("Could not open config file: " + path);
            std::string text;
            char buffer[4096];
            size_t count;
            while ((count = std::fread(buffer, 1, sizeof buffer, file)) > 0) text.append(buffer, count);
            std::fclose(file);
            const LoadedConfig loaded = loadConfig(text, path);
            std::printf("%s is a valid configuration. Every setting, with where its value came from:\n%s", path.c_str(), renderResolvedSettings(loaded).c_str());
            std::fputs(resource_estimate::render(resource_estimate::estimate(loaded.config), resource_estimate::readMachineResources(loaded.config)).c_str(), stdout);
            return 0;
        } catch (const std::exception& error) {
            std::fprintf(stderr, "Config error: %s\n", error.what());
            return 1;
        }
    }
    std::fprintf(stderr, "Unrecognized or incomplete request \"%s\".\n%s", command.c_str(), usageText().c_str());
    return 1;
}

} // namespace config_schema
