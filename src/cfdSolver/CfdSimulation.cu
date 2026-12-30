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

#include "resources/ResourceEstimate.h"
#include "output/MeshTables.h"
#include "setup/StartingFields.h"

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

/// @return The starting field of the velocity component along `axis`.
initial_fields_file::Field velocityFieldOf(size_t axis) {
    using initial_fields_file::Field;
    static const XYZ<Field> fields(Field::VelocityX, Field::VelocityY, Field::VelocityZ);
    return fields[axis];
}

/// @brief Starts both time levels of `field`, which `kind` names, from its starting value in `config`: the one number that every cell takes, or the value of each cell that a file gives or a random start draws.
template<typename Real>
void startLevels(TimeDependentField<Real>& field, initial_fields_file::Field kind, const SimulationConfig& config, const StaggeredGrid& grid) {
    const StartingValue& start = starting_fields::valueOf(config, kind);
    if (start.isNumber()) field.fillLevels((Real)start.number());
    else {
        const HostField<Real> values = starting_fields::cellValuesOf<Real>(config, kind, grid);
        field.uploadLevels(values.cells, values.cells);
    }
}

/// @brief Starts the pressure from its starting value in `config`: the one number that every cell takes, or the value of each cell that a file gives or a random start draws.
template<typename Real>
void startPressure(FlowFields<Real>& fields, const SimulationConfig& config, const StaggeredGrid& grid) {
    const initial_fields_file::Field kind = initial_fields_file::Field::Pressure;
    const StartingValue& start = starting_fields::valueOf(config, kind);
    if (start.isNumber()) fields.pressure.fill((Real)start.number(), fields.pressureCorrection.handle());
    else fields.pressure.upload(starting_fields::cellValuesOf<Real>(config, kind, grid).cells, fields.pressureCorrection.handle());
}

/// @brief Says in Conv.out which cell the history probe `probe` reads and where the centre of that cell is.
void reportProbeSite(const RunLog& log, size_t probe, const ProbeSite& site) {
    const std::string file = probe == 0 ? "History.dat" : RunLog::extraHistoryFileName(probe - 1);
    log.report("    %-22s cell (%d, %d, %d)   centre at x=%.8g  y=%.8g  z=%.8g\n", file.c_str(), site.cell.x, site.cell.y, site.cell.z,
               site.centre.x, site.centre.y, site.centre.z);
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
    if (config_.restartFile) startFromRestartFile();
    else startFresh();
}

template<typename Real>
void CfdSimulation<Real>::startFromRestartFile() {
    RestartData<Real> restart = RestartFile::load<Real>(config_);
    fields_.uploadLevels(restart.current, restart.old ? *restart.old : restart.current);
    fields_.pressure.upload(restart.pressure.cells, fields_.pressureCorrection.handle());
    elapsedTime_ = (double)restart.elapsedTime;
    startNotes_ = std::move(restart.notes);
}

template<typename Real>
void CfdSimulation<Real>::startFresh() {
    startFields();
    synchStartingFields();
    elapsedTime_ = 0.0;
    startNotes_ = starting_fields::notesOnTheStart(config_);
}

template<typename Real>
void CfdSimulation<Real>::startFields() {
    using initial_fields_file::Field;
    startLevels(fields_.temperature, Field::TemperatureDeviation, config_, grid_);
    for (size_t axis = 0; axis < 3; ++axis) startLevels(fields_.velocity[axis], velocityFieldOf(axis), config_, grid_);
    startPressure(fields_, config_, grid_);
}

template<typename Real>
void CfdSimulation<Real>::synchStartingFields() {
    fields_.temperature.synch();
    for (size_t axis = 0; axis < 3; ++axis) fields_.velocity[axis].synch();
    fields_.pressureCorrection.synch();
}

template<typename Real>
void CfdSimulation<Real>::run() {
    RunLog log(config_);
    reportStartOfRun(log);
    const FieldFiles<Real> files(log, config_, mesh_);
    reportInitialState(log);
    const double seconds = stepToTheEnd(log, files);
    log.console(" Time integration lasted %.3f   seconds\n", seconds);
    if (config_.writeCpuTime) log.appendCpuSeconds(seconds);
    finishRun(log, files);
}

template<typename Real>
void CfdSimulation<Real>::reportStartOfRun(const RunLog& log) const {
    for (const std::string& note : startNotes_) log.report("%s\n", note.c_str());
    if constexpr (sizeof(Real) == 4) reportSinglePrecision(log);
    reportHistoryProbes(log);
}

template<typename Real>
void CfdSimulation<Real>::reportInitialState(const RunLog& log) {
    if (config_.printMeshTables) log.reportToFileOnly("%s", MeshTables::render(mesh_).c_str());
    if (config_.printInitialDiagnostics) log.console(" Initial: Nu= %.15g   Ekin= %.15g\n", (double)monitor_.nusselt(), (double)monitor_.kineticEnergy());
}

template<typename Real>
double CfdSimulation<Real>::stepToTheEnd(RunLog& log, const FieldFiles<Real>& files) {
    const double endTime = elapsedTime_ + config_.runDuration;
    stepNumberAtStart_ = std::llround(elapsedTime_ / config_.timeStep);
    const auto started = std::chrono::steady_clock::now();
    bool over = false;
    while (!over) over = runIsOver(step(log, files, endTime), endTime);
    return resource_estimate::secondsSince(started);
}

template<typename Real>
void CfdSimulation<Real>::reportSinglePrecision(const RunLog& log) const {
    log.report("  Single precision: this run computes with 32-bit numbers (numerics.floating_point_precision), which keep about 7 significant digits.\n");
    if (config_.epsConvergence > 0.0 && config_.epsConvergence < 1e-6)
        log.report("  Note: stop_early_when_largest_residual_is_below is %g, below the 1e-6 or so that 32-bit numbers can be expected to reach, so the run may not stop early.\n",
                   config_.epsConvergence);
}

template<typename Real>
void CfdSimulation<Real>::countStep() {
    ++iteration_;
    elapsedTime_ += config_.timeStep;
}

template<typename Real>
std::optional<Residuals<Real>> CfdSimulation<Real>::advanceFlow(bool makeConservationCheck) {
    countStep();
    const bool checkNow = makeConservationCheck && conservationCheck_ && iteration_ % config_.conservationCheckEvery == 0;
    const bool residualsWanted = config_.usesResidualsAtStep(iteration_);
    return checkNow ? stepper_.advance(*conservationCheck_, residualsWanted) : stepper_.advance(residualsWanted);
}

template<typename Real>
std::optional<Residuals<Real>> CfdSimulation<Real>::step(RunLog& log, const FieldFiles<Real>& files, double endTime) {
    const std::optional<Residuals<Real>> residuals = advanceFlow(true);
    recordAndReport(log, residuals, endTime);
    writeCheckpointAndSnapshot(log, files);
    return residuals;
}

template<typename Real>
void CfdSimulation<Real>::recordAndReport(RunLog& log, const std::optional<Residuals<Real>>& residuals, double endTime) {
    if (log.recordsSerie() && iteration_ % config_.serieEvery == 0) recordSerie(log);
    if (timeAverage_) timeAverage_->accumulate(elapsedTime_);
    if (!config_.reportsAtStep(iteration_)) return;
    reportIteration(log, residuals.value(), endTime);
    requireFiniteFlow(residuals.value());
}

template<typename Real>
void CfdSimulation<Real>::requireFiniteFlow(const Residuals<Real>& residuals) const {
    if (residuals.areFinite()) return;
    throw std::runtime_error(plain_text::textOf("The flow is not finite: at step ", iteration_, " of this run, Time=", plain_text::numberText(elapsedTime_, 8), ", a residual is NaN or infinite. ",
                                                "The run is stopped, since nothing it computes from here on means anything. A time step that is too large for the flow does this; "
                                                "numerics.start_up_time_step_size and numerics.start_up_total_time take the first stretch of the run at a smaller one."));
}

template<typename Real>
void CfdSimulation<Real>::writeCheckpointAndSnapshot(const RunLog& log, const FieldFiles<Real>& files) const {
    if (iteration_ % config_.checkpointEvery == 0) writeCheckpoint(log);
    const long long stepNumber = stepNumberAtStart_ + iteration_;
    if (config_.snapshotEvery > 0 && stepNumber % config_.snapshotEvery == 0) writeSnapshot(log, files, stepNumber);
}

template<typename Real>
void CfdSimulation<Real>::rehearseStep() {
    advanceFlow(false);
    if (config_.writeSerieAndHistory && iteration_ % config_.serieEvery == 0) (void)monitor_.measureSerie();
    if (timeAverage_) timeAverage_->accumulate(elapsedTime_);
    fields_.synch();
}

template<typename Real>
void CfdSimulation<Real>::takeBareStep() {
    countStep();
    (void)stepper_.advance(false);
}

template<typename Real>
resource_estimate::SpeedMeasurement CfdSimulation<Real>::timeSteps(const resource_estimate::SpeedPlan& plan) {
    return resource_estimate::timeSteps(plan, resource_estimate::precisionOfNumbers<Real>(), [this] { rehearseStep(); });
}

template<typename Real>
bool CfdSimulation<Real>::runIsOver(const std::optional<Residuals<Real>>& residuals, double endTime) const {
    return (residuals && converged(*residuals)) || !(elapsedTime_ < endTime);
}

template<typename Real>
bool CfdSimulation<Real>::converged(const Residuals<Real>& residuals) const {
    const Real worst = config_.includePressureCorrectionInConvergence ? residuals.worstWithPressureCorrection() : residuals.worst();
    return worst < (Real)config_.epsConvergence;
}

template<typename Real>
void CfdSimulation<Real>::finishRun(const RunLog& log, const FieldFiles<Real>& files) {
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

template<typename Real>
void CfdSimulation<Real>::reportHistoryProbes(const RunLog& log) const {
    const std::vector<ProbeSite>& sites = monitor_.probeSites();
    if (sites.size() < 2 || !log.recordsSerie()) return;
    log.report("  History probes, with the cell each reads (counted from 1 along x, y and z) and the position of that cell's centre:\n");
    for (size_t probe = 0; probe < sites.size(); ++probe) reportProbeSite(log, probe, sites[probe]);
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

template<typename Real>
void CfdSimulation<Real>::writeCheckpoint(const RunLog& log) const {
    const CheckpointData<Real> data = CheckpointIO::download(fields_, (Real)elapsedTime_);
    CheckpointIO::writeData(log.path(kCheckpointFileName), grid_, data);
    if (config_.alsoWriteConvDdd) ConvDdd::write(log.path("Conv.ddd"), config_.temperatureBoundaries, data);
}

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

/// The folder, inside a run's folder, that the start-up of the run writes into.
constexpr const char* kStartUpFolder = "start_up";

/// @brief Runs a simulation with numbers of type `Real` from the flow that `config` starts: the restart file it names, or else its starting values.
template<typename Real>
void runFrom(const SimulationConfig& config) {
    CfdSimulation<Real> simulation(config);
    simulation.initialize();
    simulation.run();
}

/**
 * @brief Takes the start-up of a run with numbers of type `Real` as a run of its own, in the folder start_up of the run's folder, which is gone from the GPUs when this returns.
 * @param config The run's configuration, which has a start-up.
 * @return The checkpoint that the start-up left, which the run resumes from.
 */
template<typename Real>
std::string takeTheStartUp(const SimulationConfig& config) {
    const SimulationConfig startUp = config.forTheStartUp().writingInto(config.outputDirectory + "/" + kStartUpFolder);
    runFrom<Real>(startUp);
    return startUp.outputDirectory + "/" + kCheckpointFileName;
}

/// @brief Runs a whole simulation with numbers of type `Real`: its start-up first, if it has one, and then the run from the flow that the start-up left.
template<typename Real>
void runIn(const SimulationConfig& config) {
    runFrom<Real>(config.hasStartUp() ? config.afterTheStartUp(takeTheStartUp<Real>(config)) : config);
}

/// @brief Rehearses a run with numbers of type `Real`.
template<typename Real>
resource_estimate::SpeedMeasurement rehearseARunIn(const SimulationConfig& config, const resource_estimate::SpeedPlan& plan) {
    const auto started = std::chrono::steady_clock::now();
    CfdSimulation<Real> simulation(config);
    simulation.initialize();
    const double setupSeconds = resource_estimate::secondsSince(started);
    return resource_estimate::withSetupSeconds(simulation.timeSteps(plan), setupSeconds);
}

} // namespace

void runSimulation(const SimulationConfig& config) {
    withPrecisionOf(config, [&](auto precision) { runIn<typename decltype(precision)::type>(config); });
}

resource_estimate::SpeedMeasurement measureSpeed(const SimulationConfig& config, const resource_estimate::SpeedPlan& plan) {
    return withPrecisionOf(config, [&](auto precision) { return rehearseARunIn<typename decltype(precision)::type>(config, plan); });
}
