/**
 * @file FileActions.h
 * @ingroup cfd_solver
 * @brief What the program does with the configuration file it is given: runs the simulation, checks the settings and times a few steps, or says the largest grid that fits; and for a file that gives the settings of lyapunov_exponents, measures the Lyapunov exponents in place of running.
 */

#ifndef CFDSOLVER_FILEACTIONS_H
#define CFDSOLVER_FILEACTIONS_H

#include <string>

#include "resources/SpeedMeasurement.h"

namespace config_schema {
struct LoadedConfig;
}

/**
 * @ingroup cfd_solver
 * @return The rehearsal that a file makes when it says "check_settings", if the settings have no mistake and this computer can take the steps: 3 warm-up steps, then at least 3 and at most 20 timed steps, stopping once the timed steps have taken 10 seconds.
 * A grid whose steps take a second or less is timed over 10 or more; one whose steps take several seconds over 3 only, so that the rehearsal stays short.
 */
resource_estimate::SpeedPlan speedTrialPlan();

/**
 * @ingroup cfd_solver
 * @brief Finds out that this computer has a GPU that CUDA can use, which every program of the project needs, so that a program can stop at once, with a message, if it has none.
 * @return 0 if the computer has one; else 3, the return value of a program that stops for want of one, after saying on stderr "GPU error: ..." and why.
 */
int checkForAGpu();

/**
 * @ingroup cfd_solver
 * @brief Reads a configuration file and does what its program.what_to_do_with_this_file says: "run", which is the default, "check_settings" or "find_largest_grid".
 *
 * "run" makes the simulation in a new folder, output_<i>, that holds a copy of the file. A file that gives the settings of lyapunov_exponents has "run" measure the
 * Lyapunov exponents and the Kaplan-Yorke dimension in place of a run, and write no file, unless output.write_lyapunov_progress_every_this_many_intervals asks for the progress of each
 * measurement to be written to Lyapunov.dat in a folder output_<i> of its own, which can be read while the measurement goes. "check_settings" lists every setting and what a run or a
 * measurement needs, and, if the file has no mistake and this computer can take a few steps of it, times them and says how long it takes; "find_largest_grid" says what grid fits.
 * Neither writes anything. A file that asks for several runs, with a number in brackets such as run(8) or with a range(start, stop, step), makes them one after the other,
 * or at the same time on the GPUs that program.use_gpus lists, each in a folder numbered after the largest number already in the folder that the
 * program is run from. Errors go to stderr as "Config error: ..." or, for a run, a rehearsal or a measurement that fails, as "Simulation error: ...", which names the run when
 * there are several, and the runs after it do not start. A computer that has no GPU that CUDA can use stops the program before the file is read, with "GPU error: ..." on stderr.
 * @param path The configuration file.
 * @param whereTheRunFolderGoes The folder that a run's folder is made in, and whose disk a check measures; the program is given the folder it is started from.
 * @return 0 on success, 1 if the file cannot be read or has a mistake, 2 if the run, the rehearsal or the measurement fails, 3 if this computer has no GPU that CUDA can use. The return value
 * is what main returns.
 */
int carryOutWhatTheFileSays(const std::string& path, const std::string& whereTheRunFolderGoes);

#endif //CFDSOLVER_FILEACTIONS_H
