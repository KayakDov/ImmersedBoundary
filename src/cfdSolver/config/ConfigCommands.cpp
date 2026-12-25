/**
 * @file ConfigCommands.cpp
 * @ingroup cfd_solver
 * @brief The command-line requests that print documentation, and the report that checking a configuration file gives.
 */

#include "ConfigCommands.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

#include "src/cfdSolver/resources/MachineResources.h"
#include "src/cfdSolver/resources/ResourceEstimate.h"
#include "src/cfdSolver/runs/SeveralRuns.h"
#include "SimulationConfigSchema.h"

namespace config_schema {

namespace {

/// @return The whole text of the file at `path`.
/// @throws std::runtime_error if the file cannot be opened.
std::string textOfFile(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open " + path + " to read it.");
    return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

/// @brief Makes the text of the file at `path` be `text`. The new text is written beside the file first, so a failure leaves the old file as it was.
/// @throws std::runtime_error if the new text cannot be written.
void replaceTextOfFile(const std::string& path, const std::string& text) {
    const std::string beside = path + ".new";
    std::ofstream file(beside, std::ios::binary);
    file << text;
    file.close();
    if (!file) throw std::runtime_error("Cannot write " + beside + ".");
    std::filesystem::rename(beside, path);
}

/// @brief Rewrites the settings in the document at `path`, the Markdown file that `referenceManualMarker()` marks, with the reference manual of the program.
/// @return 0 if the file was rewritten, or 1, after saying why on the error output, if it was not.
int rewriteReferenceManualIn(const std::string& path) {
    try {
        replaceTextOfFile(path, withTheReferenceManual(textOfFile(path)));
    } catch (const std::exception& problem) {
        std::fprintf(stderr, "%s\n", problem.what());
        return 1;
    }
    std::printf("%s now holds the reference manual of every setting, as this program prints it.\n", path.c_str());
    return 0;
}

/**
 * @brief Prints `text` on the standard output.
 * @return 0, the status of a request that was met.
 */
int printed(const std::string& text) {
    std::fputs(text.c_str(), stdout);
    return 0;
}

} // namespace

std::string usageText() {
    return "Usage:\n"
           "  cfdSolver <config.json>                  Does what the file says to do with it: runs the simulation, unless the file's\n"
           "                                           program.what_to_do_with_this_file asks for its settings to be checked and a few steps\n"
           "                                           timed, or for the largest grid to be found. A file that gives the settings of\n"
           "                                           lyapunov_exponents measures the Lyapunov exponents in place of a run.\n"
           "  cfdSolver --explain <word>               Documents every setting whose name, Fortran variable or summary contains the word.\n"
           "  cfdSolver --list-settings                Lists every setting with a one-line summary.\n"
           "  cfdSolver --reference-manual [<file>]    Prints the reference manual of every setting, in Markdown; or, given the README, rewrites the settings in it.\n"
           "  cfdSolver --help                         Prints this list.\n"
           "\n"
           "A complete configuration to start from, with a comment on every line, is in the folder docs/cfdSolver/exampleConfigs of the project:\n" +
           exampleFileName(ExampleFor::OneGpu) + " for a computer with one GPU, " + exampleFileName(ExampleFor::TwoGpus) + " for one with two.\n";
}

int runConfigCommand(int argc, char** argv) {
    if (argc < 2 || std::strncmp(argv[1], "--", 2) != 0) return -1;
    const std::string command = argv[1];
    if (command == "--help") return printed(usageText());
    if (command == "--list-settings" && argc == 2) return printed(renderSettingList());
    if (command == "--reference-manual" && argc == 2) return printed(renderReferenceMarkdown());
    if (command == "--reference-manual" && argc == 3) return rewriteReferenceManualIn(argv[2]);
    if (command == "--explain" && argc == 3) return printed(renderSearch(argv[2]));
    std::fprintf(stderr, "Unrecognized or incomplete request \"%s\".\n%s", command.c_str(), usageText().c_str());
    return 1;
}

namespace {

/// @return The paragraph, with an empty line before it, that says how the runs differ when the file asks for several; empty when it asks for one.
std::string paragraphOnTheRuns(const SimulationConfig& config) {
    const std::string note = several_runs::noteOnTheRuns(config);
    return note.empty() ? "" : "\n" + wrapText(note, 100, "  ") + "\n";
}

} // namespace

std::string checkReport(const LoadedConfig& loaded, const std::string& path) {
    return path + " is a valid configuration. Every setting, with where its value came from:\n" + renderResolvedSettings(loaded) +
           resource_estimate::render(resource_estimate::estimate(loaded.config), resource_estimate::readMachineResources(loaded.config)) + paragraphOnTheRuns(loaded.config);
}

} // namespace config_schema
