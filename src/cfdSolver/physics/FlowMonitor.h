/**
 * @file FlowMonitor.h
 * @ingroup cfd_solver
 * @brief The numbers a run reports about its flow.
 */

#ifndef CFDSOLVER_FLOWMONITOR_H
#define CFDSOLVER_FLOWMONITOR_H

#include <algorithm>
#include <vector>

#include "../fields/FlowFields.h"
#include "../fields/StaggeredGrid.h"
#include "../setup/DeviceMesh.h"
#include "../setup/Mesh.h"
#include "Reduction.h"
#include "ResultBatch.h"

/**
 * @ingroup cfd_solver
 * @brief The two numbers a history probe records.
 * @tparam Real Floating-point type.
 */
template<typename Real>
struct ProbeSample {
    Real velocityZ;   ///< Vertical velocity at the probe.
    Real temperature; ///< Temperature deviation at the probe.
};

/**
 * @ingroup cfd_solver
 * @brief The numbers a time series records at the end of a step: four for the run, and two more for each extra history probe.
 * @tparam Real Floating-point type.
 */
template<typename Real>
struct SerieSample {
    Real kineticEnergy;    ///< Total kinetic energy.
    Real nusselt;          ///< Nusselt number over the x = 0 wall.
    Real probeVelocityZ;   ///< Vertical velocity at the probe of History.dat.
    Real probeTemperature; ///< Temperature deviation at the probe of History.dat.
    std::vector<ProbeSample<Real>> extraProbes; ///< What each extra history probe reads, in the order of the configuration's lists; empty if there are none.
};

/**
 * @ingroup cfd_solver
 * @brief Where one history probe reads.
 */
struct ProbeSite {
    XYZ<int> cell;      ///< The cell, numbered from 1 along each axis as the fields are. The temperature is read there and the z velocity at the face above it.
    XYZ<double> centre; ///< The position of that cell's centre.
};

/**
 * @ingroup cfd_solver
 * @brief Measures the current flow: kinetic energy, Nusselt numbers and the values at the history probes.
 *
 * Every method waits for its answer. Call them between time steps.
 * @tparam Real Floating-point type.
 */
template<typename Real>
class FlowMonitor {
public:
    /**
     * @param config Grid size, cavity ratios, temperature boundary kinds and the probe positions.
     * @param mesh Places the probes: the one of History.dat by default mid-height, mid-depth, at the cell centre nearest x = 0.05, as in the original.
     * @param meshes Device copies of the mesh spacing, one per GPU; must outlive this object.
     * @param fields The flow; must outlive this object.
     * @throws std::invalid_argument if the lists of extra probe positions that are not empty differ in length, which a configuration that was loaded from a file never does.
     */
    FlowMonitor(const SimulationConfig& config, const Mesh<Real>& mesh, const DeviceMeshes<Real>& meshes, FlowFields<Real>& fields);

    /// @return Where every history probe reads: the one of History.dat first, then the extra probes in the order of the configuration's lists.
    const std::vector<ProbeSite>& probeSites() const { return sites_; }

    /// @return Total kinetic energy.
    Real kineticEnergy();

    /// @return Nusselt number over the x = 0 wall.
    Real nusselt();

    /// @return Nusselt number along the mid-depth line of the x = 0 wall; the line is the middle cell along y, wherever the probe is.
    Real midplaneNusselt();

    /// @return Vertical velocity at the probe of History.dat.
    Real probeVelocityZ() const { return fields_.velocity[2].readCurrent(velocityZCell(sites_.front().cell)); }

    /// @return Temperature deviation at the probe of History.dat.
    Real probeTemperature() const { return fields_.temperature.readCurrent(sites_.front().cell); }

    /**
     * @brief Measures kineticEnergy(), nusselt(), probeVelocityZ() and probeTemperature(), and the two values at each extra probe, at once.
     *
     * Launches them all, waits once and copies the numbers to the host together.
     * @return The values the methods return one by one, and what each extra probe reads.
     */
    SerieSample<Real> measureSerie();

private:
    /// @brief Starts the copies of the velocity and the temperature at each probe, two for each probe, into the slots of the batch of the series.
    void copyProbeCellsToTheBatch();

    /// @return The sample that the numbers of the batch make: the values of the series, and what the extra probes read.
    SerieSample<Real> sampleFrom(const std::vector<Real>& values) const;

    /**
     * @param cell A cell of the grid.
     * @return The cell at which the z velocity is read for a probe in `cell`: the one above it, which is the same cell number, except that the top cell
     * has no face above it among the stored z velocities, so the face below it, the highest one, is read there.
     */
    XYZ<int> velocityZCell(const XYZ<int>& cell) const { return XYZ<int>(cell.x, cell.y, std::min(cell.z, highestZFace_)); }

    Real aspectRatio_, widthRatio_;
    WallBoundaries temperatureBoundaries_;
    FlowFields<Real>& fields_;
    XYZ<int> cellCentred_;
    int highestZFace_;               ///< How many faces the z velocity is stored on along z: the highest face number.
    std::vector<ProbeSite> sites_;   ///< The probe of History.dat, then the extra probes.
    int midplaneY_;
    ResultBatch<Real> serie_;
    Reduction<Real> energy_, heatFlux_;
    Spacing<Real> energySpacing_, heatFluxSpacing_;
};

#endif //CFDSOLVER_FLOWMONITOR_H
