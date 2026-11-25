/**
 * @file CfdSimulation.cu
 * @ingroup cfd_solver
 * @brief Implementation of CfdSimulation.
 */

#include "CfdSimulation.h"

#include <chrono>
#include <stdexcept>

#include "output/MeshTables.h"

template<typename Real>
CfdSimulation<Real>::CfdSimulation(SimulationConfig config)
    : config_(std::move(config)), grid_(config_), coefficients_(config_), mesh_(Mesh<Real>::generate(config_)),
      deviceMeshes_(mesh_, config_), fields_(GpuSolverBuilder::build<Real>(config_, coefficients_, mesh_)),
      stepper_(config_, coefficients_, deviceMeshes_, fields_), monitor_(config_, mesh_, deviceMeshes_, fields_) {
    if (config_.runConservationChecks) conservationCheck_.emplace(config_, deviceMeshes_, fields_);
    if (config_.timeAveragingEnabled) timeAverage_.emplace(config_, fields_);
}

template<typename Real>
void CfdSimulation<Real>::initialize() {
    if (!config_.restartFile) {
        startFresh();
        return;
    }
    RestartData<Real> restart = RestartFile::load<Real>(config_);
    fields_.uploadLevels(restart.current, restart.old ? *restart.old : restart.current);
    fields_.pressure.upload(restart.pressure.cells, fields_.pressureCorrection.handle());
    elapsedTime_ = restart.elapsedTime;
    restartNotes_ = std::move(restart.notes);
}

/// Every field starts as a constant, by default a small one, which keeps the first relative residuals finite.
template<typename Real>
void CfdSimulation<Real>::startFresh() {
    fields_.temperature.fillLevels((Real)config_.initialTemperature);
    fields_.velocity[0].fillLevels((Real)config_.initialVelocityX);
    fields_.velocity[1].fillLevels((Real)config_.initialVelocityY);
    fields_.velocity[2].fillLevels((Real)config_.initialVelocityZ);
    fields_.pressure.fill((Real)config_.initialPressure, fields_.pressureCorrection.handle());
    fields_.temperature.synch();
    for (size_t axis = 0; axis < 3; ++axis) fields_.velocity[axis].synch();
    fields_.pressureCorrection.synch();
    elapsedTime_ = Real(0);
}

template<typename Real>
void CfdSimulation<Real>::run() {
    RunLog log(config_);
    for (const std::string& note : restartNotes_) log.report("%s\n", note.c_str());
    const FieldFiles<Real> files(log, config_, mesh_);
    if (config_.printMeshTables) log.reportToFileOnly("%s", MeshTables::render(mesh_).c_str());
    if (config_.printInitialDiagnostics) log.console(" Initial: Nu= %.15g   Ekin= %.15g\n", (double)monitor_.nusselt(), (double)monitor_.kineticEnergy());
    const Real endTime = elapsedTime_ + (Real)config_.runDuration;
    const auto started = std::chrono::steady_clock::now();
    std::optional<StopReason> reason;
    while (!reason) reason = stopReason(step(log, endTime), endTime);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    log.console(" Time integration lasted %.3f   seconds\n", seconds);
    if (config_.writeCpuTime) log.appendCpuSeconds(seconds);
    finishRun(log, files, *reason);
}

template<typename Real>
Residuals<Real> CfdSimulation<Real>::step(RunLog& log, Real endTime) {
    ++iteration_;
    elapsedTime_ += (Real)config_.timeStep;
    const bool checkNow = conservationCheck_ && iteration_ % config_.conservationCheckEvery == 0;
    const Residuals<Real> residuals = checkNow ? stepper_.advance(*conservationCheck_) : stepper_.advance();
    if (log.recordsSerie() && iteration_ % config_.serieEvery == 0) recordSerie(log);
    if (timeAverage_) timeAverage_->accumulate(elapsedTime_);
    if (iteration_ % config_.printEvery == 0) reportIteration(log, residuals, endTime);
    if (iteration_ % config_.checkpointEvery == 0) writeCheckpoint(log);
    return residuals;
}

/// The original's order: convergence first, then the end time. Its ItMax stops nothing; the step limit is this program's own, off unless the configuration turns it on.
template<typename Real>
std::optional<typename CfdSimulation<Real>::StopReason> CfdSimulation<Real>::stopReason(const Residuals<Real>& residuals, Real endTime) const {
    const Real worst = config_.includePressureCorrectionInConvergence ? residuals.worstWithPressureCorrection() : residuals.worst();
    if (worst < (Real)config_.epsConvergence) return StopReason::Converged;
    if (!(elapsedTime_ < endTime)) return StopReason::EndTimeReached;
    if (config_.enforceMaxIterations && iteration_ >= config_.maxIterations) return StopReason::StepLimit;
    return std::nullopt;
}

/// The checkpoint is the instantaneous final state, written before the averages replace the flow; the average along y then describes the averaged flow.
template<typename Real>
void CfdSimulation<Real>::finishRun(const RunLog& log, const FieldFiles<Real>& files, StopReason reason) {
    if (reason == StopReason::StepLimit)
        log.report("\n  Stopped after %d steps, the limit set by maximum_number_of_time_steps, before the end time or a steady state.\n", iteration_);
    writeCheckpoint(log);
    if (config_.writeFieldSnapshots) files.writeSnapshots(fields_);
    if (timeAverage_) timeAverage_->finalize(files);
    const HostFlow<Real> finalFlow = fields_.downloadCurrent();
    if (config_.writeSteadyStateDdd)
        files.writeSteadyState(finalFlow, fields_.pressure.download(fields_.pressureCorrection.handle()), timeAverage_.has_value());
    reportFinal(log);
    AverageFlow::run(config_, mesh_, coefficients_.gravitationalScale, finalFlow, log);
}

template<typename Real>
void CfdSimulation<Real>::recordSerie(RunLog& log) {
    const SerieSample<Real> sample = monitor_.measureSerie();
    log.appendSerie((double)elapsedTime_, (double)sample.kineticEnergy, (double)sample.nusselt);
    log.appendHistory((double)elapsedTime_, (double)sample.probeVelocityZ, (double)sample.probeTemperature);
}

template<typename Real>
void CfdSimulation<Real>::reportIteration(const RunLog& log, const Residuals<Real>& residuals, Real endTime) const {
    log.report("\n  Istp=%6d   Time Step=%11.4g   Time=%15.8g   End Time=%15.8g\n",
               iteration_, (double)config_.timeStep, (double)elapsedTime_, (double)endTime);
    log.report("  RNSx=%11.4g  RNSy=%11.4g  RNSz=%11.4g  RTmpr=%11.4g  RDP=%11.4g\n", (double)residuals.velocity.x,
               (double)residuals.velocity.y, (double)residuals.velocity.z, (double)residuals.temperature, (double)residuals.pressureCorrection);
}

template<typename Real>
void CfdSimulation<Real>::reportFinal(const RunLog& log) {
    log.report("           Nusselt number  = %.15g\n", (double)monitor_.nusselt());
    log.report("  Midplane Nusselt number  = %.15g\n", (double)monitor_.midplaneNusselt());
    log.report("            kinetic energy = %.15g\n", (double)monitor_.kineticEnergy());
}

/// The flow is copied from the GPUs once and written in each format the configuration asks for.
template<typename Real>
void CfdSimulation<Real>::writeCheckpoint(const RunLog& log) const {
    const CheckpointData<Real> data = CheckpointIO::download(fields_, elapsedTime_);
    CheckpointIO::writeData(log.path("checkpoint.cfdc"), grid_, data);
    if (config_.alsoWriteConvDdd) ConvDdd::write(log.path("Conv.ddd"), config_.temperatureBoundaries, data);
}

template class CfdSimulation<double>;
template class CfdSimulation<float>;
