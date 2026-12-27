#pragma once

/**
 * @file SmallCavity.h
 * @brief The configuration of a small cavity, for the tests that step a flow on a GPU.
 */

#include "config/SimulationConfig.h"

namespace cfdtest {

/// @brief Puts every field of `config` on GPU 0.
inline void putEveryFieldOnGpu0(SimulationConfig& config) {
    for (FieldGpuConfig* field : {&config.gpuTemperature, &config.gpuVelocity.x, &config.gpuVelocity.y, &config.gpuVelocity.z, &config.gpuPressure, &config.gpuPotential})
        field->device = 0;
}

/**
 * @param hartmann The Hartmann number; 0 is no magnetic field.
 * @return A small cavity with every field on GPU 0, a heated wall along x and walls that let no heat through along y and z.
 */
inline SimulationConfig smallCavity(double hartmann) {
    SimulationConfig config;
    config.gridIntervals = XYZ<int>(6, 5, 7);
    config.aspectRatio = 1.5;
    config.widthRatio = 0.8;
    config.grashof = 1000.0;
    config.prandtl = 0.054;
    config.hartmann = hartmann;
    config.timeStep = 1e-4;
    config.temperatureBoundaries = WallBoundaries(BoundaryKind::Dirichlet, BoundaryKind::Neumann, BoundaryKind::Neumann);
    putEveryFieldOnGpu0(config);
    return config;
}

} // namespace cfdtest
