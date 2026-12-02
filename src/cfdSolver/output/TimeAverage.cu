/**
 * @file TimeAverage.cu
 * @ingroup cfd_solver
 * @brief Implementation of TimeAverage.
 */

#include "TimeAverage.h"

#include <cmath>

#include "../physics/ElementwiseOps.cuh"
#include "../physics/KernelLaunch.h"

namespace {

/// @return A zeroed field with `field`'s extents on `field`'s GPU.
template<typename Real>
GpuField<Real> allocateLike(const SolvedField<Real>& field) {
    return GpuField<Real>::allocate(field.view().extents(), field.handle());
}

} // namespace

template<typename Real>
TimeAverage<Real>::TimeAverage(const SimulationConfig& config, FlowFields<Real>& fields)
    : config_(config), fields_(fields),
      velocity_{allocateLike<Real>(fields.velocity[0]), allocateLike<Real>(fields.velocity[1]), allocateLike<Real>(fields.velocity[2])},
      temperature_(allocateLike<Real>(fields.temperature)),
      pressure_(GpuField<Real>::allocate(fields.pressure.extents(), fields.pressureCorrection.handle())) {
    for (size_t mode = 0; mode < config.fourierFrequencies.size(); ++mode) {
        cosines_.push_back(allocateLike<Real>(fields.temperature));
        sines_.push_back(allocateLike<Real>(fields.temperature));
    }
}

template<typename Real>
void TimeAverage<Real>::add(const GpuField<Real>& accumulator, FieldView<Real> source, Handle& hand, Real factor) const {
    const KernelPrep threads = threadPerCell(accumulator.extents());
    accumulateScaledKernel<Real><<<threads.numBlocks, threads.threadsPerBlock, 0, hand>>>(accumulator.view(), source, factor);
}

template<typename Real>
void TimeAverage<Real>::accumulate(double elapsedTime) {
    const Real timeStep = (Real)config_.timeStep;
    Handle& temperatureHand = fields_.temperature.handle();
    for (size_t axis = 0; axis < 3; ++axis)
        add(velocity_[axis], fields_.velocity[axis].currentView(), fields_.velocity[axis].handle(), timeStep);
    add(temperature_, fields_.temperature.currentView(), temperatureHand, timeStep);
    add(pressure_, fields_.pressure.view(), fields_.pressureCorrection.handle(), timeStep);
    for (size_t mode = 0; mode < cosines_.size(); ++mode) {
        const Real angle = fourierAngle<Real>(config_.fourierFrequencies[mode], elapsedTime);
        add(cosines_[mode], fields_.temperature.currentView(), temperatureHand, timeStep * std::cos(angle));
        add(sines_[mode], fields_.temperature.currentView(), temperatureHand, timeStep * std::sin(angle));
    }
}

/// Averages divide by the configured run duration, as the original does; Fourier amplitudes carry an extra factor of 2.
template<typename Real>
void TimeAverage<Real>::scaleAccumulators() const {
    const Real inverseDuration = Real(1) / (Real)config_.runDuration;
    const auto scale = [&](const GpuField<Real>& accumulator, Handle& hand, Real factor) {
        const KernelPrep threads = threadPerCell(accumulator.extents());
        scaleKernel<Real><<<threads.numBlocks, threads.threadsPerBlock, 0, hand>>>(accumulator.view(), factor);
    };
    for (size_t axis = 0; axis < 3; ++axis) scale(velocity_[axis], fields_.velocity[axis].handle(), inverseDuration);
    scale(temperature_, fields_.temperature.handle(), inverseDuration);
    scale(pressure_, fields_.pressureCorrection.handle(), inverseDuration);
    for (size_t mode = 0; mode < cosines_.size(); ++mode) {
        scale(cosines_[mode], fields_.temperature.handle(), Real(2) * inverseDuration);
        scale(sines_[mode], fields_.temperature.handle(), Real(2) * inverseDuration);
    }
}

template<typename Real>
std::vector<HostField<Real>> TimeAverage<Real>::downloadModes(const std::vector<GpuField<Real>>& modes) const {
    std::vector<HostField<Real>> amplitudes;
    for (const GpuField<Real>& mode : modes) amplitudes.push_back(mode.download(fields_.temperature.handle()));
    return amplitudes;
}

/// The old time levels stay as they are; only the current level is overwritten.
template<typename Real>
void TimeAverage<Real>::replaceFlowWithAverages() {
    for (size_t axis = 0; axis < 3; ++axis) fields_.velocity[axis].replaceCurrent(velocity_[axis]);
    fields_.temperature.replaceCurrent(temperature_);
    fields_.pressure.copyFrom(pressure_, fields_.pressureCorrection.handle());
    fields_.synch();
}

/// The velocity files hold the instantaneous flow, as the original's do, although their names say "average".
template<typename Real>
void TimeAverage<Real>::finalize(const FieldFiles<Real>& files) {
    const char* const instantaneousFiles[] = {"Vx_av.dat", "Vy_av.dat", "Vz_av.dat"};
    for (size_t axis = 0; axis < 3; ++axis) files.writeVelocity(instantaneousFiles[axis], axis, fields_.velocity[axis].downloadCurrent());
    scaleAccumulators();
    const auto averageVelocity = [&](size_t axis) { return velocity_[axis].download(fields_.velocity[axis].handle()); };
    const HostField<Real> temperature = temperature_.download(fields_.temperature.handle());
    files.writeTemperature("Tmpr_av.dat", temperature);
    files.writeAmplitudes(temperature, downloadModes(cosines_), downloadModes(sines_));
    const HostField<Real> pressure = pressure_.download(fields_.pressureCorrection.handle());
    if (config_.writePressureAverage) files.writePressure("Pres_av.dat", pressure);
    files.writeBinaryAverages({averageVelocity(0), averageVelocity(1), averageVelocity(2)}, temperature, pressure);
    replaceFlowWithAverages();
}

template class TimeAverage<double>;
template class TimeAverage<float>;
