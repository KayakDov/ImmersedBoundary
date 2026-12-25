/**
 * @file RunWords.h
 * @ingroup cfd_solver
 * @brief The words that name one of the runs of a file and say how many runs the file asks for and how they go, as the terminal, Conv.out, the check report and the estimate say them.
 */

#ifndef CFDSOLVER_RUNWORDS_H
#define CFDSOLVER_RUNWORDS_H

#include <cstddef>
#include <string>
#include <vector>

#include "../config/SimulationConfig.h"

/// @ingroup cfd_solver
/// @brief The words about the runs of a file.
namespace run_words {

/// @brief How many runs a file asks for, and how they go.
struct RunsAsked {
    size_t runs = 1;          ///< All the runs of the file.
    size_t points = 1;        ///< How many points the ranges of the physics section make; one for a file with none.
    int runsAtEachPoint = 1;  ///< The number of runs in program.what_to_do_with_this_file.
    std::vector<int> gpus;    ///< program.use_gpus, for several runs; empty for runs that go one after the other.
};

/**
 * @param config A configuration that a file gives.
 * @return What the file asks for.
 */
RunsAsked askedBy(const SimulationConfig& config);

/**
 * @param asked What a file asks for.
 * @return The part of a sentence that follows "The file asks for": how many runs, how they are divided between the points of the ranges if there are several, how they go, and the settings
 * that say so: "10 runs, one after the other (program.what_to_do_with_this_file)", or "225 runs, 5 at each of the 45 points of the ranges, 2 at a time, on GPUs 0 and 1
 * (program.what_to_do_with_this_file and program.use_gpus)".
 */
std::string describe(const RunsAsked& asked);

/**
 * @param config The configuration of one run, as several_runs::configOfRun() gives it.
 * @return Which run it is, counting every run of the file: "run 3 of 10". Where ranges give the file several points and each point has several runs, it also says which point it is at
 * and which start it is there: "run 7 of 20 (point 2 of 4, start 3 of 5)".
 */
std::string nameOf(const SimulationConfig& config);

} // namespace run_words

#endif //CFDSOLVER_RUNWORDS_H
