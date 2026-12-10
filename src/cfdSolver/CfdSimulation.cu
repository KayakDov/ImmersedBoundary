/**
 * @file CfdSimulation.cu
 * @ingroup cfd_solver
 * @brief Implementation of CfdSimulation.
 */

#include "CfdSimulation.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

#include "ResourceEstimate.h"
#include "output/MeshTables.h"
#include "setup/InitialFieldsFile.h"

namespace {

/**
 * @param config A run's configuration.
 * @return The configuration, once this computer is known to have every GPU that it puts a field on.
 * @throws std::runtime_error naming the GPUs that this computer lacks and the settings that choose them, if it lacks any. Nothing has been made or written by then.
 */
SimulationConfig withEveryGpuItNames(SimulationConfig config) {
    const std::string lacking = resource_estimate::lackingGpusMessage(config);
    if (!lacking.empty()) throw std::runtime_error(lacking);
    return config;
}

/// @return A number as text with up to 15 significant digits.
std::string numberText(double value) {
    char text[32];
    std::snprintf(text, sizeof text, "%.15g", value);
    return text;
}

/// @return The constant that a field starts from when the initial fields file does not set it.
double constantOf(const SimulationConfig& config, initial_fields_file::Field field) {
    switch (field) {
        case initial_fields_file::Field::TemperatureDeviation: return config.initialTemperature;
        case initial_fields_file::Field::VelocityX: return config.initialVelocityX;
        case initial_fields_file::Field::VelocityY: return config.initialVelocityY;
        case initial_fields_file::Field::VelocityZ: return config.initialVelocityZ;
        case initial_fields_file::Field::Pressure: break;
    }
    return config.initialPressure;
}

/// @brief Starts both time levels of a field from the values the initial fields file gave it, or from the constant if the file did not set it.
template<typename Real>
void startLevels(TimeDependentField<Real>& field, const std::optional<HostField<Real>>& fromFile, double constant) {
    if (fromFile) field.uploadLevels(fromFile->cells, fromFile->cells);
    else field.fillLevels((Real)constant);
}

} // namespace

template<typename Real>
CfdSimulation<Real>::CfdSimulation(SimulationConfig config)
    : config_(withEveryGpuItNames(std::move(config))), grid_(config_), coefficients_(config_), mesh_(Mesh<Real>::generate(config_)),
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
    elapsedTime_ = (double)restart.elapsedTime;
    startNotes_ = std::move(restart.notes);
}

/// Every field starts as a constant, by default a small one, which keeps the first relative residuals finite. A field that the initial fields file sets starts from the file's values instead.
template<typename Real>
void CfdSimulation<Real>::startFresh() {
    initial_fields_file::Contents<Real> file;
    if (config_.initialFieldsFile) file = initial_fields_file::read<Real>(*config_.initialFieldsFile, grid_);
    using initial_fields_file::Field;
    startLevels(fields_.temperature, file.temperature, constantOf(config_, Field::TemperatureDeviation));
    startLevels(fields_.velocity[0], file.velocity[0], constantOf(config_, Field::VelocityX));
    startLevels(fields_.velocity[1], file.velocity[1], constantOf(config_, Field::VelocityY));
    startLevels(fields_.velocity[2], file.velocity[2], constantOf(config_, Field::VelocityZ));
    if (file.pressure) fields_.pressure.upload(file.pressure->cells, fields_.pressureCorrection.handle());
    else fields_.pressure.fill((Real)constantOf(config_, Field::Pressure), fields_.pressureCorrection.handle());
    fields_.temperature.synch();
    for (size_t axis = 0; axis < 3; ++axis) fields_.velocity[axis].synch();
    fields_.pressureCorrection.synch();
    elapsedTime_ = 0.0;
    if (config_.initialFieldsFile) noteInitialFieldsFile(file);
}

/// Says in Conv.out which fields came from the file and which started from their constants, so that a run's log shows where its start came from.
template<typename Real>
void CfdSimulation<Real>::noteInitialFieldsFile(const initial_fields_file::Contents<Real>& file) {
    std::string given;
    for (const std::string& name : file.namesOfFieldsSet()) given += (given.empty() ? "" : ", ") + name;
    startNotes_.push_back(" Initial values are read from " + *config_.initialFieldsFile + ", which sets: " + given + ".");
    std::string others;
    for (const initial_fields_file::FieldName& known : initial_fields_file::fieldNames())
        if (!file.of(known.field)) others += (others.empty() ? "" : ", ") + known.name + " = " + numberText(constantOf(config_, known.field));
    if (!others.empty()) startNotes_.push_back(" The fields it does not set start from their constants in the initial_conditions section: " + others + ".");
}

template<typename Real>
void CfdSimulation<Real>::run() {
    RunLog log(config_);
    for (const std::string& note : startNotes_) log.report("%s\n", note.c_str());
    if constexpr (sizeof(Real) == 4) reportSinglePrecision(log);
    reportHistoryProbes(log);
    const FieldFiles<Real> files(log, config_, mesh_);
    if (config_.printMeshTables) log.reportToFileOnly("%s", MeshTables::render(mesh_).c_str());
    if (config_.printInitialDiagnostics) log.console(" Initial: Nu= %.15g   Ekin= %.15g\n", (double)monitor_.nusselt(), (double)monitor_.kineticEnergy());
    const double endTime = elapsedTime_ + config_.runDuration;
    stepNumberAtStart_ = std::llround(elapsedTime_ / config_.timeStep);
    const auto started = std::chrono::steady_clock::now();
    std::optional<StopReason> reason;
    while (!reason) reason = stopReason(step(log, files, endTime), endTime);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    log.console(" Time integration lasted %.3f   seconds\n", seconds);
    if (config_.writeCpuTime) log.appendCpuSeconds(seconds);
    finishRun(log, files, *reason);
}

/// Says in Conv.out that the run is in single precision, since nothing else in it shows that, and warns of a stop threshold that 32-bit numbers cannot be expected to reach.
template<typename Real>
void CfdSimulation<Real>::reportSinglePrecision(const RunLog& log) const {
    log.report("  Single precision: this run computes with 32-bit numbers (numerics.floating_point_precision), which keep about 7 significant digits.\n");
    if (config_.epsConvergence > 0.0 && config_.epsConvergence < 1e-6)
        log.report("  Note: stop_early_when_largest_residual_is_below is %g, below the 1e-6 or so that 32-bit numbers can be expected to reach, so the run may not stop early.\n",
                   config_.epsConvergence);
}

/// The conservation check, where the run makes one and the caller wants it, is part of the step: it looks at the flow between the correction of the velocity and the advance of the time levels. The residuals are measured only at the steps where something uses them.
template<typename Real>
std::optional<Residuals<Real>> CfdSimulation<Real>::advanceFlow(bool makeConservationCheck) {
    ++iteration_;
    elapsedTime_ += config_.timeStep;
    const bool checkNow = makeConservationCheck && conservationCheck_ && iteration_ % config_.conservationCheckEvery == 0;
    const bool residualsWanted = config_.usesResidualsAtStep(iteration_);
    return checkNow ? stepper_.advance(*conservationCheck_, residualsWanted) : stepper_.advance(residualsWanted);
}

template<typename Real>
std::optional<Residuals<Real>> CfdSimulation<Real>::step(RunLog& log, const FieldFiles<Real>& files, double endTime) {
    const std::optional<Residuals<Real>> residuals = advanceFlow(true);
    if (log.recordsSerie() && iteration_ % config_.serieEvery == 0) recordSerie(log);
    if (timeAverage_) timeAverage_->accumulate(elapsedTime_);
    if (config_.reportsAtStep(iteration_)) reportIteration(log, residuals.value(), endTime);
    if (iteration_ % config_.checkpointEvery == 0) writeCheckpoint(log);
    const long long stepNumber = stepNumberAtStart_ + iteration_;
    if (config_.snapshotEvery > 0 && stepNumber % config_.snapshotEvery == 0) writeSnapshot(log, files, stepNumber);
    return residuals;
}

/// What a step does on the GPUs and nothing it writes or prints; the wait at the end is for the accumulation of the averages and the probes, which a run leaves to run on beside the next step.
template<typename Real>
void CfdSimulation<Real>::rehearseStep() {
    advanceFlow(false);
    if (config_.writeSerieAndHistory && iteration_ % config_.serieEvery == 0) (void)monitor_.measureSerie();
    if (timeAverage_) timeAverage_->accumulate(elapsedTime_);
    fields_.synch();
}

template<typename Real>
resource_estimate::SpeedMeasurement CfdSimulation<Real>::timeSteps(const resource_estimate::SpeedPlan& plan) {
    if (plan.warmUpSteps < 0 || plan.fewestTimedSteps < 1 || plan.mostTimedSteps < plan.fewestTimedSteps || plan.secondsToSpend < 0.0)
        throw std::invalid_argument("CfdSimulation::timeSteps: a rehearsal needs a warm-up of no steps or more, one timed step or more, no fewer at most than at least, and no negative seconds");
    using Clock = std::chrono::steady_clock;
    resource_estimate::SpeedMeasurement measurement;
    for (int step = 0; step < plan.warmUpSteps; ++step) rehearseStep();
    measurement.warmUpSteps = plan.warmUpSteps;
    measurement.precision = sizeof(Real) == sizeof(float) ? Precision::Single : Precision::Double;
    measurement.fastestStepSeconds = std::numeric_limits<double>::infinity();
    double total = 0.0;
    while (resource_estimate::anotherStepIsToBeTimed(plan, measurement.timedSteps, total)) {
        const auto started = Clock::now();
        rehearseStep();
        const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
        total += seconds;
        ++measurement.timedSteps;
        measurement.fastestStepSeconds = std::min(measurement.fastestStepSeconds, seconds);
        measurement.slowestStepSeconds = std::max(measurement.slowestStepSeconds, seconds);
    }
    measurement.secondsPerStep = total / measurement.timedSteps;
    return measurement;
}

/// The original's order: convergence first, then the end time. Its ItMax stops nothing; the step limit is this program's own, off unless the configuration turns it on. A step that measured no residuals cannot have converged.
template<typename Real>
std::optional<typename CfdSimulation<Real>::StopReason> CfdSimulation<Real>::stopReason(const std::optional<Residuals<Real>>& residuals, double endTime) const {
    if (residuals && converged(*residuals)) return StopReason::Converged;
    if (!(elapsedTime_ < endTime)) return StopReason::EndTimeReached;
    if (config_.enforceMaxIterations && iteration_ >= config_.maxIterations) return StopReason::StepLimit;
    return std::nullopt;
}

/// Whether the largest residual is below the threshold. A NaN is below nothing, so a broken run never counts as converged.
template<typename Real>
bool CfdSimulation<Real>::converged(const Residuals<Real>& residuals) const {
    const Real worst = config_.includePressureCorrectionInConvergence ? residuals.worstWithPressureCorrection() : residuals.worst();
    return worst < (Real)config_.epsConvergence;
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
    log.appendSerie(elapsedTime_, (double)sample.kineticEnergy, (double)sample.nusselt);
    log.appendHistory(elapsedTime_, (double)sample.probeVelocityZ, (double)sample.probeTemperature);
    for (size_t probe = 0; probe < sample.extraProbes.size(); ++probe)
        log.appendExtraHistory(probe, elapsedTime_, (double)sample.extraProbes[probe].velocityZ, (double)sample.extraProbes[probe].temperature);
}

/// With only the probe of History.dat, as the original has, nothing is said; with extra probes, one line for each says which cell it reads, so that a position that falls between cells can be seen to have landed where it was meant to.
template<typename Real>
void CfdSimulation<Real>::reportHistoryProbes(const RunLog& log) const {
    const std::vector<ProbeSite>& sites = monitor_.probeSites();
    if (sites.size() < 2 || !log.recordsSerie()) return;
    log.report("  History probes, with the cell each reads (counted from 1 along x, y and z) and the position of that cell's centre:\n");
    for (size_t probe = 0; probe < sites.size(); ++probe) {
        const std::string file = probe == 0 ? "History.dat" : RunLog::extraHistoryFileName(probe - 1);
        const ProbeSite& site = sites[probe];
        log.report("    %-22s cell (%d, %d, %d)   centre at x=%.8g  y=%.8g  z=%.8g\n", file.c_str(), site.cell.x, site.cell.y, site.cell.z,
                   site.centre.x, site.centre.y, site.centre.z);
    }
}

template<typename Real>
void CfdSimulation<Real>::reportIteration(const RunLog& log, const Residuals<Real>& residuals, double endTime) const {
    log.report("\n  Istp=%6d   Time Step=%11.4g   Time=%15.8g   End Time=%15.8g\n",
               iteration_, (double)config_.timeStep, elapsedTime_, endTime);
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
    const CheckpointData<Real> data = CheckpointIO::download(fields_, (Real)elapsedTime_);
    CheckpointIO::writeData(log.path("checkpoint.cfdc"), grid_, data);
    if (config_.alsoWriteConvDdd) ConvDdd::write(log.path("Conv.ddd"), config_.temperatureBoundaries, data);
}

/// The folder's name is the number of the step in eight digits, so that the folders sort in time order, and a run that resumes, which continues the count, does not write into the folders of the run before it.
template<typename Real>
void CfdSimulation<Real>::writeSnapshot(const RunLog& log, const FieldFiles<Real>& files, long long stepNumber) const {
    char folder[48];
    std::snprintf(folder, sizeof folder, "snapshot_step_%08lld", stepNumber);
    files.writeSnapshotsInto(fields_, folder);
    log.report("  Snapshot of the six fields after step %lld, Time=%.8g, written to %s/\n", stepNumber, elapsedTime_, folder);
}

template class CfdSimulation<double>;
template class CfdSimulation<float>;

namespace {

/// @brief Runs a whole simulation with numbers of type `Real`.
template<typename Real>
void runIn(const SimulationConfig& config) {
    CfdSimulation<Real> simulation(config);
    simulation.initialize();
    simulation.run();
}

/// @brief Rehearses a run with numbers of type `Real`.
template<typename Real>
resource_estimate::SpeedMeasurement rehearseIn(const SimulationConfig& config, const resource_estimate::SpeedPlan& plan) {
    const auto started = std::chrono::steady_clock::now();
    CfdSimulation<Real> simulation(config);
    simulation.initialize();
    const double setupSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    resource_estimate::SpeedMeasurement measurement = simulation.timeSteps(plan);
    measurement.setupSeconds = setupSeconds;
    return measurement;
}

} // namespace

void runSimulation(const SimulationConfig& config) {
    switch (config.precision) {
        case Precision::Double: runIn<double>(config); return;
        case Precision::Single: runIn<float>(config); return;
    }
    throw std::logic_error("runSimulation: the precision is neither double nor single");
}

resource_estimate::SpeedMeasurement measureSpeed(const SimulationConfig& config, const resource_estimate::SpeedPlan& plan) {
    switch (config.precision) {
        case Precision::Double: return rehearseIn<double>(config, plan);
        case Precision::Single: return rehearseIn<float>(config, plan);
    }
    throw std::logic_error("measureSpeed: the precision is neither double nor single");
}
