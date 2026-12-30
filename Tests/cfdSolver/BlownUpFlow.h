#ifndef CFDSOLVER_TESTS_BLOWNUPFLOW_H
#define CFDSOLVER_TESTS_BLOWNUPFLOW_H

/**
 * @file BlownUpFlow.h
 * @brief A flow that is not finite from the start, for the tests of what the program does when a flow blows up: a configuration that resumes from a checkpoint with a NaN in it.
 */

#include <filesystem>
#include <limits>

#include "config/SimulationConfig.h"
#include "fields/StaggeredGrid.h"
#include "setup/CheckpointIO.h"

namespace cfd_blown_up {

/**
 * @param config A configuration of a run.
 * @param file Where to write the checkpoint, a file in a folder of the test's own that exists.
 * @return `config`, changed to resume from the checkpoint that `file` then holds: the temperature is NaN in its first cell and every other number is zero. The NaN spreads to the whole flow within
 * a step or two, through the solves along each line of cells.
 */
inline SimulationConfig resumingFromANaN(SimulationConfig config, const std::filesystem::path& file) {
    const StaggeredGrid grid(config);
    CheckpointData<double> data = CheckpointData<double>::zeros(grid);
    data.current.temperature.cells.front() = std::numeric_limits<double>::quiet_NaN();
    CheckpointIO::writeData<double>(file.string(), grid, data);
    config.restartFile = file.string();
    return config;
}

}  // namespace cfd_blown_up

#endif  // CFDSOLVER_TESTS_BLOWNUPFLOW_H
