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

/// @return The reduction of the change of the velocity component along `axis`, which runs on that component's stream and writes its slot of the residual batch.
template<typename Real>
Reduction<Real> velocityChangeOf(FlowFields<Real>& fields, ResultBatch<Real>& residualBatch, size_t axis) {
    return Reduction<Real>(fields.velocity[axis].handle(), residualBatch.slot(axis));
}

/**
 * @brief Launches `kernel` with a thread for each cell of the right-hand side of `field`, on the stream of `field`, and then launches the solve of `field`.
 * @param field The field whose right-hand side the kernel builds.
 * @param kernel A kernel that takes the right-hand side first and then `inputs`.
 * @param inputs What the kernel reads besides the right-hand side.
 */
template<typename Field, typename Kernel, typename... Inputs>
void launchRightHandSideAndSolve(Field& field, Kernel kernel, Inputs... inputs) {
    const auto rightHandSide = field.rightHandSide();
    const KernelPrep threads = threadPerCell(rightHandSide.extents());
    kernel<<<threads.numBlocks, threads.threadsPerBlock, 0, field.handle()>>>(rightHandSide, inputs...);
    CHECK_CUDA_ERROR(cudaGetLastError());
    field.solve();
}

} // namespace

template<typename Real>
TimeStepper<Real>::TimeStepper(const SimulationConfig& config, const Coefficients<Real>& coefficients, const DeviceMeshes<Real>& meshes,
                               FlowFields<Real>& fields)
    : coefficients_(coefficients),
      temperatureBoundaries_(config.temperatureBoundaries), potentialBoundaries_(config.potentialBoundaries),
      meshes_(meshes), fields_(fields),
      potentialShift_(fields.potential.handle()),
      residualBatch_(residualWriters(fields)),
      temperatureChange_(fields.temperature.handle(), residualBatch_.slot(temperatureSlot)),
      velocityChange_(velocityChangeOf(fields, residualBatch_, 0), velocityChangeOf(fields, residualBatch_, 1), velocityChangeOf(fields, residualBatch_, 2)),
      correctionSize_(fields.pressureCorrection.handle(), residualBatch_.slot(correctionSlot)) {}

template<typename Real>
std::optional<Residuals<Real>> TimeStepper<Real>::advance(bool residualsWanted) {
    const std::optional<Residuals<Real>> residuals = solveStep(residualsWanted);
    advanceTimeLevels();
    return residuals;
}

template<typename Real>
std::optional<Residuals<Real>> TimeStepper<Real>::advance(ConservationCheck<Real>& check, bool residualsWanted) {
    const std::optional<Residuals<Real>> residuals = solveStep(residualsWanted);
    check.run();
    advanceTimeLevels();
    return residuals;
}

template<typename Real>
std::optional<Residuals<Real>> TimeStepper<Real>::solveStep(bool residualsWanted) {
    fields_.remote.release();
    launchTemperature();
    launchPotential();
    launchVelocityY();
    launchForcedVelocities();
    projectVelocity();
    if (residualsWanted) return measureResiduals();
    fields_.synch();
    return std::nullopt;
}

template<typename Real>
MomentumInputs<Real> TimeStepper<Real>::momentumInputs(size_t axis) const {
    Handle& reader = fields_.velocity[axis].handle();
    return MomentumInputs<Real>{fields_.currentVelocityOn(reader), fields_.velocity[axis].oldView(),
                                fields_.pressureOn(reader), meshOf(fields_.velocity[axis]).spacing(),
                                coefficients_.velocityTimeDerivative, coefficients_.momentumScale};
}

template<typename Real>
LorentzInputs<Real> TimeStepper<Real>::lorentzInputs(Handle& reader) const {
    return LorentzInputs<Real>{fields_.solvedOn(reader, fields_.potential), potentialBoundaries_, coefficients_.electromagnetic};
}

template<typename Real>
TemperatureInputs<Real> TimeStepper<Real>::temperatureInputs() const {
    const TimeDependentField<Real>& temperature = fields_.temperature;
    const DeviceMesh<Real>& mesh = meshOf(temperature);
    return TemperatureInputs<Real>{temperature.currentView(), temperature.oldView(), mesh.conductionProfile(),
                                   fields_.currentVelocityOn(temperature.handle()), mesh.spacing(), temperatureBoundaries_,
                                   coefficients_.temperatureTimeDerivative, coefficients_.temperatureScale};
}

template<typename Real>
BuoyancyInputs<Real> TimeStepper<Real>::buoyancyInputs() const {
    const TimeDependentField<Real>& velocityZ = fields_.velocity[2];
    return BuoyancyInputs<Real>{fields_.solvedOn(velocityZ.handle(), fields_.temperature), meshOf(velocityZ).conductionProfile(), coefficients_.buoyancy};
}

template<typename Real>
void TimeStepper<Real>::launchTemperature() {
    launchRightHandSideAndSolve(fields_.temperature, temperatureRightHandSideKernel<Real>, temperatureInputs());
}

template<typename Real>
void TimeStepper<Real>::launchPotential() {
    if (!coefficients_.electricPotentialActs()) return;
    SolvedField<Real>& potential = fields_.potential;
    const XYZ<FieldView<Real>> velocity = fields_.currentVelocityOn(potential.handle());
    launchRightHandSideAndSolve(potential, potentialRightHandSideKernel<Real>, velocity.x, velocity.z, meshOf(potential).spacing());
    potentialShift_.apply(potential.solutionField());
}

template<typename Real>
void TimeStepper<Real>::launchVelocityX() {
    TimeDependentField<Real>& velocity = fields_.velocity[0];
    launchRightHandSideAndSolve(velocity, velocityXRightHandSideKernel<Real>, momentumInputs(0), lorentzInputs(velocity.handle()));
}

template<typename Real>
void TimeStepper<Real>::launchVelocityY() {
    launchRightHandSideAndSolve(fields_.velocity[1], velocityYRightHandSideKernel<Real>, momentumInputs(1));
}

template<typename Real>
void TimeStepper<Real>::launchVelocityZ() {
    TimeDependentField<Real>& velocity = fields_.velocity[2];
    launchRightHandSideAndSolve(velocity, velocityZRightHandSideKernel<Real>, momentumInputs(2), buoyancyInputs(), lorentzInputs(velocity.handle()));
}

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
    launchRightHandSideAndSolve(correction, pressureCorrectionRightHandSideKernel<Real>, fields_.solvedVelocityOn(correction.handle()),
                                meshOf(correction).spacing(), coefficients_.pressureSourceScale);
}

template<typename Real>
void TimeStepper<Real>::projectVelocity() {
    for (size_t axis = 0; axis < 3; ++axis) fields_.velocity[axis].synch();
    fields_.remote.release();
    solvePressureCorrection();
    fields_.pressureCorrection.synch();
    const FieldView<Real> correction = fields_.pressureCorrection.view();
    launchVelocityCorrections(correction);
    addCorrectionToPressure();
}

template<typename Real>
void TimeStepper<Real>::addCorrectionToPressure() {
    Handle& hand = fields_.pressureCorrection.handle();
    SimpleArray<Real> pressure = fields_.pressure.array();
    pressure.add(fields_.pressureCorrection.array(), &GPUScalar<Real>::get(1, hand), &hand);
}

template<typename Real>
void TimeStepper<Real>::launchVelocityCorrections(const FieldView<Real>& correction) {
    const KernelPrep threads = threadPerCell(correction.extents());
    for (size_t axis = 0; axis < 3; ++axis) {
        Handle& hand = fields_.velocity[axis].handle();
        correctVelocityKernel<Real><<<threads.numBlocks, threads.threadsPerBlock, 0, hand>>>(
            fields_.velocity[axis].view(), fields_.solvedOn(hand, fields_.pressureCorrection), meshOf(fields_.velocity[axis]).spacing(), axis, coefficients_.correctionStep);
        CHECK_CUDA_ERROR(cudaGetLastError());
    }
}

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
