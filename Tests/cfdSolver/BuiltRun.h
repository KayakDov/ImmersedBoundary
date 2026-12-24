#pragma once

/**
 * @file BuiltRun.h
 * @brief The mesh, the fields and the device meshes of a run, built as CfdSimulation builds them, for the tests that need them without a whole simulation.
 */

#include "config/SimulationConfig.h"
#include "physics/Coefficients.h"
#include "setup/DeviceMesh.h"
#include "setup/GpuSolverSetup.h"
#include "setup/Mesh.h"

#include <utility>

namespace cfdtest {

/// @brief A run's mesh, fields and device meshes, built as CfdSimulation builds them.
template<typename Real>
struct BuiltRun {
    /// @param configuration The configuration of the run, whose fields are made on the GPUs that it names.
    explicit BuiltRun(SimulationConfig configuration)
        : config(std::move(configuration)), coefficients(config), mesh(Mesh<Real>::generate(config)), meshes(mesh, config),
          fields(GpuSolverBuilder::build<Real>(config, coefficients, mesh)) {}

    SimulationConfig config;
    Coefficients<Real> coefficients;
    Mesh<Real> mesh;
    DeviceMeshes<Real> meshes;
    FlowFields<Real> fields;
};

} // namespace cfdtest
