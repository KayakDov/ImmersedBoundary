/**
 * @file GpuSolverSetup.h
 * @ingroup cfd_solver
 * @brief Builds the flow's fields and their solvers.
 */

#ifndef CFDSOLVER_GPUSOLVERSETUP_H
#define CFDSOLVER_GPUSOLVERSETUP_H

#include "../fields/FlowFields.h"
#include "../physics/Coefficients.h"
#include "Mesh.h"

/**
 * @ingroup cfd_solver
 * @brief Allocates every field of a run and builds its eigendecomposition solver.
 */
class GpuSolverBuilder {
public:
    /**
     * @brief Builds all fields, zero-filled, each with a solver for its own equation.
     * @param config Grid size, boundary kinds and each field's GPU and algorithm.
     * @param coefficients Supplies the Helmholtz shifts.
     * @param mesh Supplies the spacing each operator is built from.
     * @return The fields.
     */
    template<typename Real>
    static FlowFields<Real> build(const SimulationConfig& config, const Coefficients<Real>& coefficients, const Mesh<Real>& mesh);
};

#endif //CFDSOLVER_GPUSOLVERSETUP_H
