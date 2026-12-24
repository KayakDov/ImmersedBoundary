/**
 * @file FieldFiles.h
 * @ingroup cfd_solver
 * @brief The run's field files.
 */

#ifndef CFDSOLVER_FIELDFILES_H
#define CFDSOLVER_FIELDFILES_H

#include <array>
#include <string>
#include <vector>

#include "../fields/FlowFields.h"
#include "../fields/StaggeredGrid.h"
#include "../setup/Mesh.h"
#include "RunLog.h"
#include "Tecplot.h"

/**
 * @ingroup cfd_solver
 * @brief Writes fields to the output directory in the original's formats, wall values included.
 * @tparam Real Floating-point type.
 */
template<typename Real>
class FieldFiles {
public:
    /**
     * @param log Supplies the output directory; must outlive this object.
     * @param config Grid size and boundary kinds.
     * @param mesh Supplies the positions written beside each value, and the conduction profile added to every temperature
     * written; must outlive this object.
     */
    FieldFiles(const RunLog& log, const SimulationConfig& config, const Mesh<Real>& mesh);

    /**
     * @brief Writes Tmpr.dat, Vx.dat, Vy.dat, Vz.dat, Potential.dat and Pres.dat from the current flow.
     *
     * The original has the same six writes, commented out. The pressure goes out without wall values.
     */
    void writeSnapshots(const FlowFields<Real>& fields) const;

    /**
     * @brief Writes the six files of writeSnapshots() into a folder of their own inside the output directory.
     *
     * The folder is made if it is missing. Files that are already in it are replaced.
     * @param fields The flow.
     * @param folder The folder's name inside the output directory.
     * @throws std::runtime_error if the folder cannot be made or a file cannot be written.
     */
    void writeSnapshotsInto(const FlowFields<Real>& fields, const std::string& folder) const;

    /**
     * @brief Writes the pressure, without wall values, to the named file; Pres.dat for a snapshot, Pres_av.dat for the time average.
     * @param fileName File in the output directory.
     * @param pressure The pressure in the cells.
     */
    void writePressure(const char* fileName, const HostField<Real>& pressure) const;

    /// @brief Writes one velocity component (axis 0 = x, 1 = y, 2 = z) to the named file.
    void writeVelocity(const char* fileName, size_t axis, const HostField<Real>& component) const;

    /// @brief Writes the temperature, deviation plus conduction profile, to the named file.
    void writeTemperature(const char* fileName, const HostField<Real>& deviation) const;

    /**
     * @brief Writes Amplitudes.dat: the mean temperature and its Fourier modes.
     * @param mean Mean temperature deviation; the conduction profile is added.
     * @param cosines Per frequency, the cosine amplitude.
     * @param sines Per frequency, the sine amplitude.
     */
    void writeAmplitudes(const HostField<Real>& mean, const std::vector<HostField<Real>>& cosines,
                         const std::vector<HostField<Real>>& sines) const;

    /**
     * @brief Writes Average_velocity.ddd: five Fortran unformatted records.
     *
     * The record markers are gfortran's default four bytes; no run of the original has confirmed the layout.
     * @param velocity Mean velocity components (x, y, z), written with wall values.
     * @param temperature Mean temperature deviation, written with wall values and without the conduction profile.
     * @param pressure Mean pressure, written as it is.
     */
    void writeBinaryAverages(const XYZ<HostField<Real>>& velocity, const HostField<Real>& temperature,
                             const HostField<Real>& pressure) const;

    /**
     * @brief Writes SteadyState.ddd: the original's commented-out record of the final flow, five Fortran unformatted records.
     *
     * The records are the velocity along x, y and z with wall values, the temperature with wall values, and the pressure as it is.
     * In the original the temperature written there is the one the main program holds after the solver returns: when time
     * averaging ran, its averaging routine has already added the conduction profile; when it did not, the profile is not added.
     * @param flow The final velocity and temperature deviation.
     * @param pressure The final pressure.
     * @param conductionProfileAdded Whether to add the conduction profile to the temperature, as the original does after time averaging.
     */
    void writeSteadyState(const HostFlow<Real>& flow, const HostField<Real>& pressure, bool conductionProfileAdded) const;

private:
    /**
     * @brief Writes five Fortran unformatted records: the three velocity components and the temperature with wall values, and the pressure as it is.
     * @param fileName The file in the output directory.
     * @param velocity The velocity components (x, y, z).
     * @param temperature The temperature deviation.
     * @param pressure The pressure.
     * @param conductionProfileAdded Whether to add the conduction profile to the temperature.
     */
    void writeFiveRecords(const char* fileName, const XYZ<HostField<Real>>& velocity, const HostField<Real>& temperature,
                          const HostField<Real>& pressure, bool conductionProfileAdded) const;

    /// @return The axes of `field`, with the walls, which give each of its cells a position.
    GridAxes<Real> axesOf(const HostField<Real>& field) const;

    /// @return The temperature at the cells and the walls: the deviation, its wall values, and the conduction profile added.
    std::vector<Real> temperatureWithWalls(const HostField<Real>& deviation) const;

    /// @return Each of `modes` at the cells and the walls.
    std::vector<std::vector<Real>> modesWithWalls(const std::vector<HostField<Real>>& modes) const;

    /// @brief Writes the electric potential, with wall values, to the named file.
    void writePotential(const char* fileName, const HostField<Real>& potential) const;

    /// @brief Writes the six files of writeSnapshots() under `prefix`, which is empty or ends in a slash.
    void writeSixFiles(const FlowFields<Real>& fields, const std::string& prefix) const;

    const RunLog& log_;
    StaggeredGrid grid_;
    WallBoundaries temperatureBoundaries_, potentialBoundaries_;
    const Mesh<Real>& mesh_;
};

#endif //CFDSOLVER_FIELDFILES_H
