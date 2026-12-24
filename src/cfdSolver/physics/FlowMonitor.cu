/**
 * @file FlowMonitor.cu
 * @ingroup cfd_solver
 * @brief Implementation of FlowMonitor.
 */

#include "FlowMonitor.h"

#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>

#include "../config/AxisNames.h"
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
 * @param gridIntervals Nx, Ny and Nz.
 * @param position Where the probe is along each axis. An axis without a position takes its middle cell, (N + 2) / 2, as the original does for y and z.
 * @return The cell the probe samples, and the position of that cell's centre.
 */
template<typename Real>
ProbeSite siteAt(const XYZ<std::vector<Real>>& centres, const XYZ<int>& gridIntervals, const XYZ<std::optional<double>>& position) {
    XYZ<int> cell = XYZ<int>::fill(0);
    XYZ<double> centre = XYZ<double>::fill(0.0);
    for (size_t axis = 0; axis < 3; ++axis) {
        cell[axis] = position[axis] ? nearestCentre(centres[axis], (Real)*position[axis]) : (gridIntervals[axis] + 2) / 2;
        centre[axis] = (double)centres[axis][cell[axis]];
    }
    return ProbeSite{cell, centre};
}

/**
 * @param config Supplies the lists of extra probe positions.
 * @param probe Which extra probe, counting from 0.
 * @return Where that probe is: entry `probe` of each list that is not empty, and no position, which is the middle cell, along an axis whose list is empty.
 */
XYZ<std::optional<double>> extraProbePosition(const SimulationConfig& config, size_t probe) {
    const auto entry = [probe](const std::vector<double>& list) -> std::optional<double> {
        return list.empty() ? std::nullopt : std::optional<double>(list[probe]);
    };
    const XYZ<std::vector<double>>& lists = config.extraHistoryProbePositions;
    return XYZ<std::optional<double>>(entry(lists.x), entry(lists.y), entry(lists.z));
}

/**
 * @param config Supplies the lists of extra probe positions.
 * @throws std::invalid_argument if a list that is not empty is shorter than the longest. A configuration read from a file never is: the loader refuses it.
 */
void requireListsOfOneLength(const SimulationConfig& config) {
    const size_t count = config.extraHistoryProbeCount();
    for (size_t axis = 0; axis < 3; ++axis) {
        const size_t length = config.extraHistoryProbePositions[axis].size();
        if (length == 0 || length == count) continue;
        throw std::invalid_argument(std::string("cfdSolver: history_probe_extra_positions.") + axisLetters[axis] + " has " + std::to_string(length) +
                                    (length == 1 ? " entry" : " entries") + ", but the longest of the three lists of extra probe positions has " +
                                    std::to_string(count) + "; the lists that are not empty must be as long as each other");
    }
}

/**
 * @param centres Cell-centre positions along each axis.
 * @param config Supplies the probe positions and the grid size.
 * @return Where every history probe reads: the probe of History.dat first, then the extra probes in the order of the lists. An axis whose position is not
 * set takes its middle cell, (N + 2) / 2, as the original does for y and z; the original puts x at the cell centre nearest 0.05, which is the default
 * position of the probe of History.dat and not of an extra probe.
 * @throws std::invalid_argument as requireListsOfOneLength() does.
 */
template<typename Real>
std::vector<ProbeSite> placeHistoryProbes(const XYZ<std::vector<Real>>& centres, const SimulationConfig& config) {
    requireListsOfOneLength(config);
    std::vector<ProbeSite> sites{siteAt(centres, config.gridIntervals, config.historyProbePosition)};
    for (size_t probe = 0; probe < config.extraHistoryProbeCount(); ++probe)
        sites.push_back(siteAt(centres, config.gridIntervals, extraProbePosition(config, probe)));
    return sites;
}

constexpr size_t energySlot = 0;   ///< Slot of the kinetic energy in the series batch.
constexpr size_t heatFluxSlot = 1; ///< Slot of the heat-flux sum.

/// @return The slot of the vertical velocity at probe number `probe` in the series batch: 0 is the probe of History.dat, and the extra probes follow it.
constexpr size_t probeVelocityZSlot(size_t probe) { return 2 + 2 * probe; }

/// @return The slot of the temperature at probe number `probe` in the series batch: 0 is the probe of History.dat, and the extra probes follow it.
constexpr size_t probeTemperatureSlot(size_t probe) { return 3 + 2 * probe; }

/// @return The stream that fills each slot of the series batch, in slot order, for a run with `probes` history probes in all.
template<typename Real>
std::vector<Handle*> serieWriters(FlowFields<Real>& fields, size_t probes) {
    std::vector<Handle*> writers(2 + 2 * probes);
    writers[energySlot] = &fields.velocity[0].handle();
    writers[heatFluxSlot] = &fields.temperature.handle();
    for (size_t probe = 0; probe < probes; ++probe) {
        writers[probeVelocityZSlot(probe)] = &fields.velocity[2].handle();
        writers[probeTemperatureSlot(probe)] = &fields.temperature.handle();
    }
    return writers;
}

} // namespace

template<typename Real>
FlowMonitor<Real>::FlowMonitor(const SimulationConfig& config, const Mesh<Real>& mesh, const DeviceMeshes<Real>& meshes,
                               FlowFields<Real>& fields)
    : aspectRatio_((Real)config.aspectRatio), widthRatio_((Real)config.widthRatio),
      temperatureBoundaries_(config.temperatureBoundaries), fields_(fields),
      cellCentred_(StaggeredGrid(config).cellCentred()), highestZFace_(StaggeredGrid(config).velocity(2).z),
      sites_(placeHistoryProbes(mesh.centres(), config)), midplaneY_((config.gridIntervals.y + 2) / 2),
      serie_(serieWriters(fields, sites_.size())),
      energy_(fields.velocity[0].handle(), serie_.slot(energySlot)),
      heatFlux_(fields.temperature.handle(), serie_.slot(heatFluxSlot)),
      energySpacing_(meshes.on(fields.velocity[0].handle()).spacing()),
      heatFluxSpacing_(meshes.on(fields.temperature.handle()).spacing()) {}

template<typename Real>
Real FlowMonitor<Real>::kineticEnergy() {
    fields_.remote.release();
    energy_.launchKineticEnergy(fields_.currentVelocityOn(fields_.velocity[0].handle()), energySpacing_, cellCentred_);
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
 * The two reductions run on their own streams and the probe cells are copied on theirs, two for each probe,
 * all into the slots of one batch, so one read brings every number over.
 */
template<typename Real>
SerieSample<Real> FlowMonitor<Real>::measureSerie() {
    fields_.remote.release();
    energy_.launchKineticEnergy(fields_.currentVelocityOn(fields_.velocity[0].handle()), energySpacing_, cellCentred_);
    heatFlux_.launchNusselt(fields_.temperature.currentView(), temperatureBoundaries_, heatFluxSpacing_);
    copyProbeCellsToTheBatch();
    return sampleFrom(serie_.read());
}

template<typename Real>
void FlowMonitor<Real>::copyProbeCellsToTheBatch() {
    for (size_t probe = 0; probe < sites_.size(); ++probe) {
        fields_.velocity[2].copyCurrentCell(velocityZCell(sites_[probe].cell), serie_.slot(probeVelocityZSlot(probe)));
        fields_.temperature.copyCurrentCell(sites_[probe].cell, serie_.slot(probeTemperatureSlot(probe)));
    }
}

template<typename Real>
SerieSample<Real> FlowMonitor<Real>::sampleFrom(const std::vector<Real>& values) const {
    SerieSample<Real> sample{values[energySlot], Diagnostics::nusseltFromSum(values[heatFluxSlot], aspectRatio_, widthRatio_),
                             values[probeVelocityZSlot(0)], values[probeTemperatureSlot(0)], {}};
    for (size_t probe = 1; probe < sites_.size(); ++probe)
        sample.extraProbes.push_back(ProbeSample<Real>{values[probeVelocityZSlot(probe)], values[probeTemperatureSlot(probe)]});
    return sample;
}

template class FlowMonitor<double>;
template class FlowMonitor<float>;
