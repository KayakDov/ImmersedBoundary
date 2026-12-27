/**
 * @file TimeStepper.h
 * @ingroup cfd_solver
 * @brief One step of the time scheme. Port of time_step_Q2D.f90.
 */

#ifndef CFDSOLVER_TIMESTEPPER_H
#define CFDSOLVER_TIMESTEPPER_H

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
    /**
     * @brief Takes the step except for the shift of the time levels. When it returns every stream is idle, the new level is solved and corrected, and the pressure is updated.
     * @param residualsWanted Whether to measure the residuals, which waits for the streams. A step that does not waits for them itself.
     * @return The residuals; nothing if they were not wanted.
     */
    std::optional<Residuals<Real>> solveStep(bool residualsWanted);

    /// @brief Launches the right-hand side and the solve of the temperature.
    void launchTemperature();

    /**
     * @brief Launches the right-hand side and the solve of the electric potential, then shifts the solution so that its first cell is zero, as the original does. The shift follows the solve on the same stream.
     *
     * Does nothing where the Lorentz force has no coefficient, which is where there is no magnetic field: nothing reads the potential then but the output, and the solve
     * is one of the larger parts of a step. The potential field stays at zero, which is what its file then holds.
     */
    void launchPotential();

    /// @brief Launches the right-hand side and the solve of the x velocity, whose right-hand side reads the new potential.
    void launchVelocityX();

    /// @brief Launches the right-hand side and the solve of the y velocity.
    void launchVelocityY();

    /// @brief Launches the right-hand side and the solve of the z velocity, whose right-hand side reads the new potential and the new temperature.
    void launchVelocityZ();

    /// @brief Launches the x and z velocities after the fields that their right-hand sides read have been solved.
    void launchForcedVelocities();

    /// @brief Launches the right-hand side and the solve of the pressure correction, from the provisional velocity.
    void solvePressureCorrection();

    /// @brief Makes the provisional velocity divergence-free and adds the correction to the pressure.
    void projectVelocity();

    /// @brief Adds the pressure correction to the pressure, on the stream of the correction.
    void addCorrectionToPressure();

    /**
     * @brief Corrects each velocity component on its own GPU, which reads the pressure correction there or, where the GPUs cannot read each other's memory, a copy of it.
     * @param correction The pressure correction.
     */
    void launchVelocityCorrections(const FieldView<Real>& correction);

    /// @return How much the step changed each field. Reading the five results, in one copy per GPU, waits for every stream that worked on the step.
    Residuals<Real> measureResiduals();

    /// @brief Ends the step: the solved level of the temperature and of each velocity component becomes the current one.
    void advanceTimeLevels();

    /// @return What the temperature's right-hand side kernel reads.
    TemperatureInputs<Real> temperatureInputs() const;

    /// @return What the right-hand side kernel of the z velocity reads to add the buoyancy.
    BuoyancyInputs<Real> buoyancyInputs() const;

    /// @return What the right-hand side kernel of the velocity component along `axis` reads.
    MomentumInputs<Real> momentumInputs(size_t axis) const;

    /// @return What a right-hand side kernel on the GPU of `reader` reads to add the force of the magnetic field.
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
    XYZ<Reduction<Real>> velocityChange_;
    Reduction<Real> correctionSize_;
};

#endif //CFDSOLVER_TIMESTEPPER_H
