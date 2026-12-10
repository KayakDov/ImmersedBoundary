/**
 * @file FileActions.h
 * @ingroup cfd_solver
 * @brief What the program does with the configuration file it is given: runs the simulation, checks the file, times a few steps, or says the largest grid that fits.
 */

#ifndef CFDSOLVER_FILEACTIONS_H
#define CFDSOLVER_FILEACTIONS_H

#include <string>

#include "SpeedMeasurement.h"

/**
 * @ingroup cfd_solver
 * @return The rehearsal that a file makes when it says "measure_speed": 3 warm-up steps, then at least 3 and at most 20 timed steps, stopping once the timed steps have taken 10 seconds.
 * A grid whose steps take a second or less is timed over 10 or more; one whose steps take several seconds over 3 only, so that the rehearsal stays short.
 */
resource_estimate::SpeedPlan speedTrialPlan();

/**
 * @ingroup cfd_solver
 * @brief Reads a configuration file and does what its program.what_to_do_with_this_file says. "run" runs the simulation, in a new folder of its own, output_<i>, which holds a copy of the
 * file; "check" prints every setting and what the run will need, and runs nothing; "measure_speed" takes a few steps, times them and says how long the run will take, and creates no folder and
 * writes no file; "find_largest_grid" says the largest grid that the GPUs hold, and runs and writes nothing. A file that does not give the setting runs.
 *
 * A run that fails before it has written anything leaves no folder, so the numbers are not used up by runs that never began. Errors go to stderr, a configuration error as
 * "Config error: ..." and a failure of the run or the rehearsal as "Simulation error: ...".
 * @param path The configuration file.
 * @param whereTheRunFolderGoes The folder that a run's folder is made in, and whose disk a check measures; the program is given the folder it is started from.
 * @return 0 on success, 1 if the file cannot be read or has a mistake, 2 if the run or the rehearsal fails. The return value is what main returns.
 */
int carryOutWhatTheFileSays(const std::string& path, const std::string& whereTheRunFolderGoes);

#endif //CFDSOLVER_FILEACTIONS_H
