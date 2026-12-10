/**
 * @file TimeStepper.h
 * @ingroup cfd_solver
 * @brief One step of the time scheme. Port of time_step_Q2D.f90.
 */

#ifndef CFDSOLVER_TIMESTEPPER_H
#define CFDSOLVER_TIMESTEPPER_H

#include <array>
#include <optional>

#include "fields/FirstCellZero.h"
#include "fields/FlowFields.h"
#include "physics/Coefficients.h"
#include "physics/ConservationCheck.h"
#include "physics/Reduction.h"
#include "physics/Residuals.h"
#include "physics/ResultBatch.h"
#include "physics/RightHandSides.cuh"
#include "setup/DeviceMesh.h"

/**
 * @ingroup cfd_solver
 * @brief Advances the flow one time step at a time.
 *
 * Each field works on its own CUDA stream. A step launches every right-hand side and solve as
 * early as its inputs allow, and waits on a stream only where another stream reads its result.
 * All streams are idle when advance() returns.
 * @tparam Real Floating-point type.
 */
template<typename Real>
class TimeStepper {
public:
    /**
     * @param config Boundary kinds.
     * @param coefficients The scheme's scalar coefficients.
     * @param meshes Device copies of the mesh spacing and the conduction profile, one per GPU; must outlive this object.
     * @param fields The flow; must outlive this object.
     */
    TimeStepper(const SimulationConfig& config, const Coefficients<Real>& coefficients, const DeviceMeshes<Real>& meshes,
                FlowFields<Real>& fields);

    /**
     * @brief Advances every field by one time step.
     * @param residualsWanted Whether to measure how much the step changed the flow. Measuring is five passes over the fields and a copy of five numbers
     * from each GPU, which a step whose residuals nobody uses is spared. The step ends the same way either way, with every stream idle.
     * @return How much the step changed the flow; nothing if `residualsWanted` is false.
     */
    std::optional<Residuals<Real>> advance(bool residualsWanted);

    /**
     * @brief Advances every field by one time step and runs a conservation check on the result, where the original runs its Check:
     * after the velocity is corrected and the pressure updated, before the time levels advance.
     * @param check The check to run.
     * @param residualsWanted As for the other advance().
     * @return How much the step changed the flow; nothing if `residualsWanted` is false.
     */
    std::optional<Residuals<Real>> advance(ConservationCheck<Real>& check, bool residualsWanted);

private:
    std::optional<Residuals<Real>> solveStep(bool residualsWanted);
    void launchTemperature();
    void launchPotential();
    void launchVelocityX();
    void launchVelocityY();
    void launchVelocityZ();
    void launchForcedVelocities();
    void solvePressureCorrection();
    void projectVelocity();
    void addCorrectionToPressure();
    void launchVelocityCorrections(const FieldView<Real>& correction);
    Residuals<Real> measureResiduals();
    void advanceTimeLevels();

    MomentumInputs<Real> momentumInputs(size_t axis) const;
    LorentzInputs<Real> lorentzInputs(Handle& reader) const;

    /// @return The mesh on the GPU that holds `field`.
    const DeviceMesh<Real>& meshOf(const SolvedField<Real>& field) const { return meshes_.on(field.handle()); }

    Coefficients<Real> coefficients_;
    WallBoundaries temperatureBoundaries_, potentialBoundaries_;
    const DeviceMeshes<Real>& meshes_;
    FlowFields<Real>& fields_;
    FirstCellZero<Real> potentialShift_;
    ResultBatch<Real> residualBatch_;
    Reduction<Real> temperatureChange_;
    std::array<Reduction<Real>, 3> velocityChange_;
    Reduction<Real> correctionSize_;
};

#endif //CFDSOLVER_TIMESTEPPER_H
