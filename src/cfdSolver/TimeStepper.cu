/**
 * @file TimeStepper.cu
 * @ingroup cfd_solver
 * @brief Implementation of TimeStepper.
 */

#include "TimeStepper.h"

#include "physics/KernelLaunch.h"

namespace {

constexpr size_t temperatureSlot = 3; ///< Slot of the temperature change in the residual batch; slots 0, 1 and 2 are the velocity components.
constexpr size_t correctionSlot = 4;  ///< Slot of the pressure correction's size.

/// @return The stream that fills each slot of the residual batch: the three velocity components, then the temperature and the pressure correction.
template<typename Real>
std::vector<Handle*> residualWriters(FlowFields<Real>& fields) {
    return {&fields.velocity[0].handle(), &fields.velocity[1].handle(), &fields.velocity[2].handle(),
            &fields.temperature.handle(), &fields.pressureCorrection.handle()};
}

} // namespace

template<typename Real>
TimeStepper<Real>::TimeStepper(const SimulationConfig& config, const Coefficients<Real>& coefficients, const DeviceMeshes<Real>& meshes,
                               FlowFields<Real>& fields)
    : coefficients_(coefficients),
      temperatureBoundaries_(config.temperatureBoundaries), potentialBoundaries_(config.potentialBoundaries),
      meshes_(meshes), fields_(fields),
      potentialReference_(Singleton<Real>::create(fields.potential.handle())),
      residualBatch_(residualWriters(fields)),
      temperatureChange_(fields.temperature.handle(), residualBatch_.slot(temperatureSlot)),
      velocityChange_{Reduction<Real>(fields.velocity[0].handle(), residualBatch_.slot(0)),
                      Reduction<Real>(fields.velocity[1].handle(), residualBatch_.slot(1)),
                      Reduction<Real>(fields.velocity[2].handle(), residualBatch_.slot(2))},
      correctionSize_(fields.pressureCorrection.handle(), residualBatch_.slot(correctionSlot)) {}

template<typename Real>
Residuals<Real> TimeStepper<Real>::advance() {
    const Residuals<Real> residuals = solveStep();
    advanceTimeLevels();
    return residuals;
}

template<typename Real>
Residuals<Real> TimeStepper<Real>::advance(ConservationCheck<Real>& check) {
    const Residuals<Real> residuals = solveStep();
    check.run();
    advanceTimeLevels();
    return residuals;
}

/// Everything of a step but the shift of the time levels. When it returns every stream is idle, the new level is solved and corrected, and the pressure is updated.
template<typename Real>
Residuals<Real> TimeStepper<Real>::solveStep() {
    fields_.remote.release();
    launchTemperature();
    launchPotential();
    launchVelocityY();
    launchForcedVelocities();
    projectVelocity();
    return measureResiduals();
}

template<typename Real>
MomentumInputs<Real> TimeStepper<Real>::momentumInputs(size_t axis) const {
    Handle& reader = fields_.velocity[axis].handle();
    return MomentumInputs<Real>{fields_.readableOn(reader, fields_.currentVelocity()), fields_.velocity[axis].oldView(),
                                fields_.readableOn(reader, fields_.pressure.view()), meshOf(fields_.velocity[axis]).spacing(),
                                coefficients_.velocityTimeDerivative, coefficients_.momentumScale};
}

template<typename Real>
LorentzInputs<Real> TimeStepper<Real>::lorentzInputs(Handle& reader) const {
    return LorentzInputs<Real>{fields_.readableOn(reader, fields_.potential.view()), potentialBoundaries_, coefficients_.electromagnetic};
}

template<typename Real>
void TimeStepper<Real>::launchTemperature() {
    TimeDependentField<Real>& temperature = fields_.temperature;
    const DeviceMesh<Real>& mesh = meshOf(temperature);
    const FieldView<Real> rhs = temperature.rightHandSide();
    const KernelPrep threads = threadPerCell(rhs.extents());
    temperatureRightHandSideKernel<Real><<<threads.numBlocks, threads.threadsPerBlock, 0, temperature.handle()>>>(
        rhs, TemperatureInputs<Real>{temperature.currentView(), temperature.oldView(), mesh.conductionProfile(),
                                     fields_.readableOn(temperature.handle(), fields_.currentVelocity()), mesh.spacing(), temperatureBoundaries_,
                                     coefficients_.temperatureTimeDerivative, coefficients_.temperatureScale});
    temperature.solve();
}

/**
 * The solved potential is shifted so that its first cell is zero, as in the original. The shift
 * follows the solve on the same stream, so nothing waits here.
 */
template<typename Real>
void TimeStepper<Real>::launchPotential() {
    SolvedField<Real>& potential = fields_.potential;
    const KernelPrep threads = threadPerCell(potential.view().extents());
    const XYZ<FieldView<Real>> velocity = fields_.readableOn(potential.handle(), fields_.currentVelocity());
    potentialRightHandSideKernel<Real><<<threads.numBlocks, threads.threadsPerBlock, 0, potential.handle()>>>(
        potential.rightHandSide(), velocity.x, velocity.z, meshOf(potential).spacing());
    potential.solve();
    potentialReference_.set(potential.array().get(0), potential.handle());
    subtractReferenceValueKernel<Real><<<threads.numBlocks, threads.threadsPerBlock, 0, potential.handle()>>>(
        potential.view(), potentialReference_.data());
}

template<typename Real>
void TimeStepper<Real>::launchVelocityX() {
    TimeDependentField<Real>& velocity = fields_.velocity[0];
    const FieldView<Real> rhs = velocity.rightHandSide();
    const KernelPrep threads = threadPerCell(rhs.extents());
    velocityXRightHandSideKernel<Real><<<threads.numBlocks, threads.threadsPerBlock, 0, velocity.handle()>>>(
        rhs, momentumInputs(0), lorentzInputs(velocity.handle()));
    velocity.solve();
}

template<typename Real>
void TimeStepper<Real>::launchVelocityY() {
    TimeDependentField<Real>& velocity = fields_.velocity[1];
    const FieldView<Real> rhs = velocity.rightHandSide();
    const KernelPrep threads = threadPerCell(rhs.extents());
    velocityYRightHandSideKernel<Real><<<threads.numBlocks, threads.threadsPerBlock, 0, velocity.handle()>>>(
        rhs, momentumInputs(1));
    velocity.solve();
}

template<typename Real>
void TimeStepper<Real>::launchVelocityZ() {
    TimeDependentField<Real>& velocity = fields_.velocity[2];
    const FieldView<Real> rhs = velocity.rightHandSide();
    const KernelPrep threads = threadPerCell(rhs.extents());
    const BuoyancyInputs<Real> buoyancy{fields_.readableOn(velocity.handle(), fields_.temperature.view()), meshOf(velocity).conductionProfile(),
                                        coefficients_.buoyancy};
    velocityZRightHandSideKernel<Real><<<threads.numBlocks, threads.threadsPerBlock, 0, velocity.handle()>>>(
        rhs, momentumInputs(2), buoyancy, lorentzInputs(velocity.handle()));
    velocity.solve();
}

/// The x momentum reads the new potential; the z momentum reads it and the new temperature.
template<typename Real>
void TimeStepper<Real>::launchForcedVelocities() {
    fields_.potential.synch();
    launchVelocityX();
    fields_.temperature.synch();
    launchVelocityZ();
}

template<typename Real>
void TimeStepper<Real>::solvePressureCorrection() {
    SolvedField<Real>& correction = fields_.pressureCorrection;
    const FieldView<Real> rhs = correction.rightHandSide();
    const KernelPrep threads = threadPerCell(rhs.extents());
    pressureCorrectionRightHandSideKernel<Real><<<threads.numBlocks, threads.threadsPerBlock, 0, correction.handle()>>>(
        rhs, fields_.readableOn(correction.handle(), fields_.solvedVelocity()), meshOf(correction).spacing(), coefficients_.pressureSourceScale);
    correction.solve();
}

/// Makes the provisional velocity divergence-free and adds the correction to the pressure.
template<typename Real>
void TimeStepper<Real>::projectVelocity() {
    for (size_t axis = 0; axis < 3; ++axis) fields_.velocity[axis].synch();
    fields_.remote.release();
    solvePressureCorrection();
    fields_.pressureCorrection.synch();
    const FieldView<Real> correction = fields_.pressureCorrection.view();
    launchVelocityCorrections(correction);
    const KernelPrep threads = threadPerCell(correction.extents());
    addIntoKernel<Real><<<threads.numBlocks, threads.threadsPerBlock, 0, fields_.pressureCorrection.handle()>>>(
        fields_.pressure.view(), correction);
}

/// Each component is corrected on its own GPU, which reads the pressure correction there or, where the GPUs cannot read each other's memory, a copy of it.
template<typename Real>
void TimeStepper<Real>::launchVelocityCorrections(const FieldView<Real>& correction) {
    const KernelPrep threads = threadPerCell(correction.extents());
    for (size_t axis = 0; axis < 3; ++axis) {
        Handle& hand = fields_.velocity[axis].handle();
        correctVelocityKernel<Real><<<threads.numBlocks, threads.threadsPerBlock, 0, hand>>>(
            fields_.velocity[axis].view(), fields_.readableOn(hand, correction), meshOf(fields_.velocity[axis]).spacing(), axis, coefficients_.correctionStep);
    }
}

/// Reading the five results, in one copy per GPU, also waits for every stream that worked on this step.
template<typename Real>
Residuals<Real> TimeStepper<Real>::measureResiduals() {
    temperatureChange_.launchMaxRelativeDifference(fields_.temperature.view(), fields_.temperature.currentView());
    for (size_t axis = 0; axis < 3; ++axis)
        velocityChange_[axis].launchMaxRelativeDifference(fields_.velocity[axis].view(), fields_.velocity[axis].currentView());
    correctionSize_.launchMaxAbsoluteValue(fields_.pressureCorrection.view());
    const std::vector<Real> change = residualBatch_.read();
    return Residuals<Real>{XYZ<Real>(change[0], change[1], change[2]), change[temperatureSlot], change[correctionSlot]};
}

template<typename Real>
void TimeStepper<Real>::advanceTimeLevels() {
    fields_.temperature.advance();
    for (size_t axis = 0; axis < 3; ++axis) fields_.velocity[axis].advance();
    CHECK_CUDA_ERROR(cudaGetLastError());
}

template class TimeStepper<double>;
template class TimeStepper<float>;
