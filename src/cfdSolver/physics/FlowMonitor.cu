/**
 * @file FlowMonitor.cu
 * @ingroup cfd_solver
 * @brief Implementation of FlowMonitor.
 */

#include "FlowMonitor.h"

#include <cmath>

#include "Diagnostics.cuh"

namespace {

/// @brief Index of the cell centre nearest `target`, walls excluded; the first one wins a tie.
template<typename Real>
int nearestCentre(const std::vector<Real>& centres, Real target) {
    int nearest = 1;
    for (int i = 2; i + 1 < (int)centres.size(); ++i)
        if (std::abs(centres[i] - target) < std::abs(centres[nearest] - target)) nearest = i;
    return nearest;
}

/**
 * @param centres Cell-centre positions along each axis.
 * @param config Supplies the probe position and the grid size.
 * @return The cell the history probe samples. An axis whose position is not set takes its middle cell, (N + 2) / 2, as the
 * original does for y and z; the original puts x at the cell centre nearest 0.05.
 */
template<typename Real>
XYZ<int> probeCell(const XYZ<std::vector<Real>>& centres, const SimulationConfig& config) {
    XYZ<int> cell(0, 0, 0);
    for (size_t axis = 0; axis < 3; ++axis) {
        const std::optional<double>& position = config.historyProbePosition[axis];
        cell[axis] = position ? nearestCentre(centres[axis], (Real)*position) : (config.gridIntervals[axis] + 2) / 2;
    }
    return cell;
}

constexpr size_t energySlot = 0;          ///< Slot of the kinetic energy in the series batch.
constexpr size_t heatFluxSlot = 1;        ///< Slot of the heat-flux sum.
constexpr size_t probeVelocityZSlot = 2;  ///< Slot of the vertical velocity at the probe.
constexpr size_t probeTemperatureSlot = 3; ///< Slot of the temperature at the probe.

/// @return The stream that fills each slot of the series batch, in slot order.
template<typename Real>
std::vector<Handle*> serieWriters(FlowFields<Real>& fields) {
    std::vector<Handle*> writers(4);
    writers[energySlot] = &fields.velocity[0].handle();
    writers[heatFluxSlot] = &fields.temperature.handle();
    writers[probeVelocityZSlot] = &fields.velocity[2].handle();
    writers[probeTemperatureSlot] = &fields.temperature.handle();
    return writers;
}

} // namespace

template<typename Real>
FlowMonitor<Real>::FlowMonitor(const SimulationConfig& config, const Mesh<Real>& mesh, const DeviceMeshes<Real>& meshes,
                               FlowFields<Real>& fields)
    : aspectRatio_((Real)config.aspectRatio), widthRatio_((Real)config.widthRatio),
      temperatureBoundaries_(config.temperatureBoundaries), fields_(fields),
      cellCentred_(StaggeredGrid(config).cellCentred()),
      probe_(probeCell(mesh.centres(), config)), midplaneY_((config.gridIntervals.y + 2) / 2),
      serie_(serieWriters(fields)),
      energy_(fields.velocity[0].handle(), serie_.slot(energySlot)),
      heatFlux_(fields.temperature.handle(), serie_.slot(heatFluxSlot)),
      energySpacing_(meshes.on(fields.velocity[0].handle()).spacing()),
      heatFluxSpacing_(meshes.on(fields.temperature.handle()).spacing()) {}

template<typename Real>
Real FlowMonitor<Real>::kineticEnergy() {
    energy_.launchKineticEnergy(fields_.currentVelocity(), energySpacing_, cellCentred_);
    return energy_.result();
}

template<typename Real>
Real FlowMonitor<Real>::nusselt() {
    heatFlux_.launchNusselt(fields_.temperature.currentView(), temperatureBoundaries_, heatFluxSpacing_);
    return Diagnostics::nusseltFromSum(heatFlux_.result(), aspectRatio_, widthRatio_);
}

template<typename Real>
Real FlowMonitor<Real>::midplaneNusselt() {
    heatFlux_.launchNusseltMiddle(fields_.temperature.currentView(), temperatureBoundaries_, heatFluxSpacing_, midplaneY_);
    return Diagnostics::nusseltMiddleFromSum(heatFlux_.result(), aspectRatio_);
}

/**
 * The two reductions run on their own streams and the two probe cells are copied on theirs,
 * all into the slots of one batch, so one read brings the four numbers over.
 */
template<typename Real>
SerieSample<Real> FlowMonitor<Real>::measureSerie() {
    energy_.launchKineticEnergy(fields_.currentVelocity(), energySpacing_, cellCentred_);
    heatFlux_.launchNusselt(fields_.temperature.currentView(), temperatureBoundaries_, heatFluxSpacing_);
    fields_.velocity[2].copyCurrentCell(probe_, serie_.slot(probeVelocityZSlot));
    fields_.temperature.copyCurrentCell(probe_, serie_.slot(probeTemperatureSlot));
    const std::vector<Real> values = serie_.read();
    return SerieSample<Real>{values[energySlot], Diagnostics::nusseltFromSum(values[heatFluxSlot], aspectRatio_, widthRatio_),
                             values[probeVelocityZSlot], values[probeTemperatureSlot]};
}

template class FlowMonitor<double>;
template class FlowMonitor<float>;
