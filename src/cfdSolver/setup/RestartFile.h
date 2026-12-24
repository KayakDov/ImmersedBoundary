/**
 * @file RestartFile.h
 * @ingroup cfd_solver
 * @brief Reads the file a run resumes from, whichever program wrote it and whatever grid it was written for.
 *
 * Two files can be resumed from: this program's own checkpoint (CheckpointIO) and the original's
 * Conv.ddd (ConvDdd). The file's grid and the size of its numbers are found from the file itself.
 * If its grid is not the run's, the flow can be interpolated onto the run's grid (GridInterpolation),
 * which is what the original's separate Mesh_Intrp program did before a run on a new grid.
 */

#ifndef CFDSOLVER_RESTARTFILE_H
#define CFDSOLVER_RESTARTFILE_H

#include <optional>
#include <string>
#include <vector>

#include "../config/SimulationConfig.h"
#include "../fields/HostField.h"

/**
 * @ingroup cfd_solver
 * @brief The flow a run starts from, on the run's grid, and what was done to the file's contents to get it.
 * @tparam Real Floating-point type of the run.
 */
template<typename Real>
struct RestartData {
    HostFlow<Real> current;            ///< Temperature and velocity at the current time level.
    HostField<Real> pressure;          ///< Cell-centred.
    std::optional<HostFlow<Real>> old; ///< Temperature and velocity one step earlier; absent when the old level is to be the current one.
    Real elapsedTime;                  ///< The clock the run starts from.
    std::vector<std::string> notes;    ///< What was read and changed, one line each, for the run's log.
};

/**
 * @ingroup cfd_solver
 * @brief Reads the file a configuration resumes from.
 */
class RestartFile {
public:
    /**
     * @brief Works out which program wrote a restart file.
     * @param path The file.
     * @param requested What the configuration says: a particular format, or detection from the file.
     * @return Either RestartFormat::Cfdc or RestartFormat::AlexConvDdd.
     * @throws std::runtime_error if the file cannot be opened, or a particular format is requested and the file is the other one.
     */
    static RestartFormat formatOf(const std::string& path, RestartFormat requested);

    /**
     * @brief Reads the restart file the configuration names and puts its flow on the run's grid.
     *
     * Everything happens in host memory; nothing here touches a GPU. When the file's grid is not
     * the run's, the flow is interpolated if the configuration allows it, the old time level is
     * set to the current one and the clock starts at 0, as the original's Mesh_Intrp leaves the file
     * it writes; otherwise the call fails.
     * @tparam Real Floating-point type of the run.
     * @param config The run's configuration, whose `restartFile` must be set.
     * @return The flow, the clock, and notes on what was done.
     * @throws std::runtime_error if the file cannot be read, is damaged, or is for another grid than the run's and interpolation is not allowed.
     */
    template<typename Real>
    static RestartData<Real> load(const SimulationConfig& config);
};

#endif //CFDSOLVER_RESTARTFILE_H
