/**
 * @file TimeAverage.cu
 * @ingroup cfd_solver
 * @brief Implementation of TimeAverage.
 */

#include "TimeAverage.h"

#include <cmath>


template<typename Real>
TimeAverage<Real>::TimeAverage(const SimulationConfig& config, FlowFields<Real>& fields)
    : config_(config), fields_(fields),
      velocity_{RunningTotal<Real>(fields.velocity[0].currentField(), fields.velocity[0].handle()),
                RunningTotal<Real>(fields.velocity[1].currentField(), fields.velocity[1].handle()),
                RunningTotal<Real>(fields.velocity[2].currentField(), fields.velocity[2].handle())},
      temperature_(fields.temperature.currentField(), fields.temperature.handle()),
      pressure_(fields.pressure, fields.pressureCorrection.handle()) {
    for (size_t mode = 0; mode < config.fourierFrequencies.size(); ++mode) {
        cosines_.emplace_back(fields.temperature.currentField(), fields.temperature.handle());
        sines_.emplace_back(fields.temperature.currentField(), fields.temperature.handle());
    }
}

template<typename Real>
void TimeAverage<Real>::accumulate(double elapsedTime) {
    const Real timeStep = (Real)config_.timeStep;
    const GpuField<Real>& temperature = fields_.temperature.currentField();
    for (size_t axis = 0; axis < 3; ++axis) velocity_[axis].add(fields_.velocity[axis].currentField(), timeStep);
    temperature_.add(temperature, timeStep);
    pressure_.add(fields_.pressure, timeStep);
    for (size_t mode = 0; mode < cosines_.size(); ++mode) {
        const Real angle = fourierAngle<Real>(config_.fourierFrequencies[mode], elapsedTime);
        cosines_[mode].add(temperature, timeStep * std::cos(angle));
        sines_[mode].add(temperature, timeStep * std::sin(angle));
    }
}

/// Averages divide by the configured run duration, as the original does; Fourier amplitudes carry an extra factor of 2.
template<typename Real>
void TimeAverage<Real>::scaleAccumulators() {
    const Real inverseDuration = Real(1) / (Real)config_.runDuration;
    for (RunningTotal<Real>& total : velocity_) total.multiply(inverseDuration);
    temperature_.multiply(inverseDuration);
    pressure_.multiply(inverseDuration);
    for (RunningTotal<Real>& total : cosines_) total.multiply(Real(2) * inverseDuration);
    for (RunningTotal<Real>& total : sines_) total.multiply(Real(2) * inverseDuration);
}

template<typename Real>
std::vector<HostField<Real>> TimeAverage<Real>::downloadModes(const std::vector<RunningTotal<Real>>& modes) const {
    std::vector<HostField<Real>> amplitudes;
    for (const RunningTotal<Real>& mode : modes) amplitudes.push_back(mode.cells().download(mode.handle()));
    return amplitudes;
}

/// The old time levels stay as they are; only the current level is overwritten.
template<typename Real>
void TimeAverage<Real>::replaceFlowWithAverages() {
    for (size_t axis = 0; axis < 3; ++axis) fields_.velocity[axis].replaceCurrent(velocity_[axis].cells());
    fields_.temperature.replaceCurrent(temperature_.cells());
    fields_.pressure.copyFrom(pressure_.cells(), fields_.pressureCorrection.handle());
    fields_.synch();
}

/// The velocity files hold the instantaneous flow, as the original's do, although their names say "average".
template<typename Real>
void TimeAverage<Real>::finalize(const FieldFiles<Real>& files) {
    const char* const instantaneousFiles[] = {"Vx_av.dat", "Vy_av.dat", "Vz_av.dat"};
    for (size_t axis = 0; axis < 3; ++axis) files.writeVelocity(instantaneousFiles[axis], axis, fields_.velocity[axis].downloadCurrent());
    scaleAccumulators();
    const auto averageVelocity = [&](size_t axis) { return velocity_[axis].cells().download(fields_.velocity[axis].handle()); };
    const HostField<Real> temperature = temperature_.cells().download(fields_.temperature.handle());
    files.writeTemperature("Tmpr_av.dat", temperature);
    files.writeAmplitudes(temperature, downloadModes(cosines_), downloadModes(sines_));
    const HostField<Real> pressure = pressure_.cells().download(fields_.pressureCorrection.handle());
    if (config_.writePressureAverage) files.writePressure("Pres_av.dat", pressure);
    files.writeBinaryAverages({averageVelocity(0), averageVelocity(1), averageVelocity(2)}, temperature, pressure);
    replaceFlowWithAverages();
}

template class TimeAverage<double>;
template class TimeAverage<float>;
