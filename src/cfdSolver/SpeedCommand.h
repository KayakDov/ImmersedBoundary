/**
 * @file SpeedCommand.h
 * @ingroup cfd_solver
 * @brief The command-line request that times a few steps of a run: `cfdSolver --measure-speed <config.json>`.
 */

#ifndef CFDSOLVER_SPEEDCOMMAND_H
#define CFDSOLVER_SPEEDCOMMAND_H

#include "SpeedMeasurement.h"

/**
 * @ingroup cfd_solver
 * @return The rehearsal that `--measure-speed` makes: 3 warm-up steps, then at least 3 and at most 20 timed steps, stopping once the timed steps have taken 10 seconds.
 * A grid whose steps take a second or less is timed over 10 or more; one whose steps take several seconds over 3 only, so that the rehearsal stays short.
 */
resource_estimate::SpeedPlan speedCommandPlan();

/**
 * @ingroup cfd_solver
 * @brief Carries out `--measure-speed`: reads the configuration, builds what a run builds, takes a few steps, and prints how long they took and how long the run will take
 * at that speed. It needs a GPU, which is why it is not among the requests of runConfigCommand(). It creates no folder and writes no file.
 * @param argc Argument count, as main receives it.
 * @param argv Arguments, as main receives them.
 * @return -1 if argv does not name this request, so that the program goes on to the others; otherwise the exit status: 0 on success, 1 for a usage or
 * configuration error, 2 if the rehearsal fails.
 */
int runSpeedCommand(int argc, char** argv);

#endif //CFDSOLVER_SPEEDCOMMAND_H
