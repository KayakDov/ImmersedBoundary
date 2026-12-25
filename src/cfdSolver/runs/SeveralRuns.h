/**
 * @file SeveralRuns.h
 * @ingroup cfd_solver
 * @brief The runs that a file asks for: the number of runs of program.what_to_do_with_this_file at each point of the ranges that the constants of the physics may be. The configuration that each run gets, the words
 * that say which run is under way and how the runs differ, and the loops that make them, one after the other or at the same time on several GPUs.
 *
 * The runs are numbered from 1 across the whole file: all the runs of the first point come first, then those of the second point, and so on. The runs at one point differ in the seed
 * that draws their random starting values (StartingFields.h): start n draws with initial.random_seed + n - 1, at every point. The points differ in the constants (Sweep.h).
 */

#ifndef CFDSOLVER_SEVERALRUNS_H
#define CFDSOLVER_SEVERALRUNS_H

#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include "../config/SimulationConfig.h"

namespace several_runs {

/**
 * @param config The configuration that a file gives.
 * @param runNumber Which of the runs of the file this is, from 1 to config.totalRuns().
 * @return A copy of the configuration that is run `runNumber`: its constants have the values of its point, its sweepPoint is the point, and its runNumber is which of the runs at that point it
 * is, which says its seed.
 * @throws std::out_of_range if `runNumber` is not one of the runs of the file.
 */
SimulationConfig configOfRun(const SimulationConfig& config, int runNumber);

/**
 * @param config The configuration of one run, as configOfRun() gives it.
 * @return The line, ending in a newline and following an empty line, that the program prints when the run starts: which run it is, at which constants, and where its starting values
 * come from. Empty when the file asks for one run only, so that a file that makes one run prints what it always did.
 */
std::string headerOf(const SimulationConfig& config);

/**
 * @param config The configuration that a file gives.
 * @return The sentence that says how many runs the file asks for, how they go and how they differ: the seeds that the first and the last of them draw with, or that every run starts from
 * the same state when no starting value is random. Empty when the file asks for one run only.
 */
std::string noteOnTheRuns(const SimulationConfig& config);

/**
 * @param config The configuration that a file gave.
 * @param folders The folder of each run, in the order of the runs.
 * @return A list that says which run is in which folder, with its constants and its seed where they differ between runs, for a person who has to find a run's files among many.
 * Empty when the file asks for one run only.
 */
std::string listFolders(const SimulationConfig& config, const std::vector<std::filesystem::path>& folders);

/**
 * @brief Does `carry` for each run in turn, with the configuration of the run, and stops at the first run that fails.
 * @param config The configuration that a file gives.
 * @param carry What to do for one run.
 * @throws std::invalid_argument if the configuration asks for fewer than one run.
 * @throws whatever `carry` throws, unchanged when the file asks for one run; when it asks for several, a std::runtime_error that says which run failed and why.
 */
void forEachRun(const SimulationConfig& config, const std::function<void(const SimulationConfig&)>& carry);

/**
 * @brief Does `carry` for each run, with up to one run going on each of the GPUs of `gpus` at the same time. A GPU that has finished its run takes the next run that has not begun, so
 * the runs begin in the order of their numbers.
 *
 * The configuration that `carry` gets is that of the run, with every field on the GPU that makes the run (SimulationConfig::withEveryFieldOn()). A GPU that is listed twice makes two
 * runs at once. When a run fails, no run begins after it; the runs that are going finish, and the failure of the first run that failed, in the order of the runs, is thrown.
 * @param config The configuration that a file gives.
 * @param gpus The GPU of each worker; as many runs go at once as there are entries.
 * @param carry What to do for one run; it is called from several threads at once, and must not touch what the others touch.
 * @throws std::invalid_argument if the configuration asks for fewer than one run.
 * @throws whatever `carry` throws, unchanged when the file asks for one run; when it asks for several, a std::runtime_error that says which run failed and why.
 */
void forEachRunOnWorkers(const SimulationConfig& config, const std::vector<int>& gpus, const std::function<void(const SimulationConfig&)>& carry);

} // namespace several_runs

#endif //CFDSOLVER_SEVERALRUNS_H
