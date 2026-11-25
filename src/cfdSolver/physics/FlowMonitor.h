/**
 * @file FlowMonitor.h
 * @ingroup cfd_solver
 * @brief The numbers a run reports about its flow.
 */

#ifndef CFDSOLVER_FLOWMONITOR_H
#define CFDSOLVER_FLOWMONITOR_H

#include "../fields/FlowFields.h"
#include "../fields/StaggeredGrid.h"
#include "../setup/DeviceMesh.h"
#include "../setup/Mesh.h"
#include "Reduction.h"
#include "ResultBatch.h"

/**
 * @ingroup cfd_solver
 * @brief The four numbers a time series records at the end of a step.
 * @tparam Real Floating-point type.
 */
template<typename Real>
struct SerieSample {
    Real kineticEnergy;    ///< Total kinetic energy.
    Real nusselt;          ///< Nusselt number over the x = 0 wall.
    Real probeVelocityZ;   ///< Vertical velocity at the probe.
    Real probeTemperature; ///< Temperature deviation at the probe.
};

/**
 * @ingroup cfd_solver
 * @brief Measures the current flow: kinetic energy, Nusselt numbers and the values at the probe point.
 *
 * Every method waits for its answer. Call them between time steps.
 * @tparam Real Floating-point type.
 */
template<typename Real>
class FlowMonitor {
public:
    /**
     * @param config Grid size, cavity ratios, temperature boundary kinds and the probe position.
     * @param mesh Places the probe: by default mid-height, mid-depth, at the cell centre nearest x = 0.05, as in the original.
     * @param meshes Device copies of the mesh spacing, one per GPU; must outlive this object.
     * @param fields The flow; must outlive this object.
     */
    FlowMonitor(const SimulationConfig& config, const Mesh<Real>& mesh, const DeviceMeshes<Real>& meshes, FlowFields<Real>& fields);

    /// @return Total kinetic energy.
    Real kineticEnergy();

    /// @return Nusselt number over the x = 0 wall.
    Real nusselt();

    /// @return Nusselt number along the mid-depth line of the x = 0 wall; the line is the middle cell along y, wherever the probe is.
    Real midplaneNusselt();

    /// @return Vertical velocity at the probe.
    Real probeVelocityZ() const { return fields_.velocity[2].readCurrent(probe_); }

    /// @return Temperature deviation at the probe.
    Real probeTemperature() const { return fields_.temperature.readCurrent(probe_); }

    /**
     * @brief Measures kineticEnergy(), nusselt(), probeVelocityZ() and probeTemperature() at once.
     *
     * Launches all four, waits once and copies the four numbers to the host together.
     * @return The values the four methods return one by one.
     */
    SerieSample<Real> measureSerie();

private:
    Real aspectRatio_, widthRatio_;
    WallBoundaries temperatureBoundaries_;
    FlowFields<Real>& fields_;
    XYZ<int> cellCentred_, probe_;
    int midplaneY_;
    ResultBatch<Real> serie_;
    Reduction<Real> energy_, heatFlux_;
    Spacing<Real> energySpacing_, heatFluxSpacing_;
};

#endif //CFDSOLVER_FLOWMONITOR_H
