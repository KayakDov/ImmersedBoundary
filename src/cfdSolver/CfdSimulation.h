/**
 * @file CfdSimulation.h
 * @ingroup cfd_solver
 * @brief One run of the solver. Replaces ConvMain_3D_Q2D.f90 and Solution_time_Q2D.f90.
 */

#ifndef CFDSOLVER_CFDSIMULATION_H
#define CFDSOLVER_CFDSIMULATION_H

#include <optional>
#include <string>
#include <vector>

#include "resources/SpeedMeasurement.h"
#include "TimeStepper.h"
#include "fields/StaggeredGrid.h"
#include "output/FieldFiles.h"
#include "output/RunLog.h"
#include "output/TimeAverage.h"
#include "physics/ConservationCheck.h"
#include "physics/FlowMonitor.h"
#include "setup/AverageFlow.h"
#include "setup/CheckpointIO.h"
#include "setup/ConvDdd.h"
#include "setup/DeviceMesh.h"
#include "setup/GpuSolverSetup.h"
#include "setup/RestartFile.h"

/**
 * @ingroup cfd_solver
 * @brief A cavity-convection run: builds the mesh and the fields, steps them in time and writes the results.
 * @tparam Real Floating-point type.
 */
template<typename Real>
class CfdSimulation {
public:
    /**
     * @brief Builds the mesh, the fields and their solvers.
     * @param config The run's configuration.
     * @throws std::runtime_error if the configuration puts a field on a GPU that this computer lacks; the message names those GPUs and the settings to change. Nothing has been made by then.
     */
    explicit CfdSimulation(SimulationConfig config);

    /// @brief Not copyable: the simulation owns the memory of its fields on the GPUs.
    CfdSimulation(const CfdSimulation&) = delete;

    /// @brief Not assignable, for the same reason.
    CfdSimulation& operator=(const CfdSimulation&) = delete;

    /**
     * @brief Sets the starting flow: the restart file named by the configuration, or else the original's small constants, with the fields that the initial fields file sets taken from it. Call once, before run().
     * @throws std::runtime_error if the restart file or the initial fields file cannot be read, is damaged, or is for another grid and interpolation is not allowed.
     */
    void initialize();

    /**
     * @brief Steps until convergence or the end time, then writes the final reports and files.
     * @throws std::runtime_error if an output file cannot be written.
     */
    void run();

    /**
     * @brief Takes steps of the time scheme and times them, as a rehearsal of a run: it writes nothing and prints nothing. Call once, after initialize(), instead of run().
     *
     * Each step does the work that a run's step does on the GPUs: the time scheme, the measurement of the residuals at the steps where a run makes it, the
     * quantities of Serie.dat and History.dat where the run records them, and the accumulation of the time averages where they are on. It makes no conservation check, which prints its findings and takes longer than an ordinary step.
     * It waits for every GPU to be idle before the clock is read.
     * The flow it leaves is that of a run that has taken the steps, which is no use for anything else.
     * @param plan How many steps to take, and how many of them to time.
     * @return The times of the steps; `setupSeconds` is left at zero for the caller, who knows how long setting up took.
     * @throws std::invalid_argument if the plan asks for no timed step, or for fewer at most than at least, or for a negative number of steps or seconds.
     */
    resource_estimate::SpeedMeasurement timeSteps(const resource_estimate::SpeedPlan& plan);

    /// @return How many steps this object has taken: those of run(), the warm-up and timed steps of timeSteps(), or the bare steps of takeBareStep().
    int stepsTaken() const { return iteration_; }

    /**
     * @brief Takes one step of the time scheme and nothing else: no residuals, no conservation check, no sample of Serie.dat or History.dat, no time average, no file.
     * Every GPU is idle when it returns. Call after initialize(), or after copyStateFrom() has set the flow. The clock and stepsTaken() advance as in a run's step.
     */
    void takeBareStep();

    /// @return How many numbers the flow between steps has; see FlowFields::stateFields(), which says which fields they are.
    size_t stateSize() const { return fields_.stateSize(); }

    /**
     * @brief Launches the copy of the flow between steps into an array, without waiting.
     * @param state stateSize() numbers on the GPU that holds every field.
     * @param hand Carries the copies; it is on that GPU.
     * @throws std::invalid_argument if `state` has another length than stateSize(), or a field is on another GPU than `hand`.
     */
    void copyStateTo(Vec<Real> state, Handle& hand) const { fields_.copyStateTo(state, hand); }

    /**
     * @brief Launches the copy of an array into the flow between steps, without waiting. The clock is not changed.
     * @param state stateSize() numbers on the GPU that holds every field, in the order that copyStateTo() writes them.
     * @param hand Carries the copies; it is on that GPU.
     * @throws std::invalid_argument if `state` has another length than stateSize(), or a field is on another GPU than `hand`.
     */
    void copyStateFrom(const Vec<Real>& state, Handle& hand) { fields_.copyStateFrom(state, hand); }

    /**
     * @param state stateSize() numbers in the order that copyStateTo() writes them, such as a state or a deviation from one.
     * @return The part of `state` that holds the pressure, as a view of the same memory.
     * @throws std::invalid_argument if `state` has another length than stateSize().
     */
    Vec<Real> pressureOf(const Vec<Real>& state) const { return fields_.pressureOf(state); }

private:
    /// @brief Moves the clock and the count of steps on by one step, which every kind of step does.
    void countStep();

    /**
     * @brief Takes one step of the time scheme. The conservation check, where the run makes one and the caller wants it, is part of the step: it looks at the flow between the correction of the velocity and the advance of the time levels.
     * @param makeConservationCheck Whether this step may make the conservation check.
     * @return The residuals, which are measured only at the steps where something uses them; nothing at the others.
     */
    std::optional<Residuals<Real>> advanceFlow(bool makeConservationCheck);

    /// @brief Does what a step does on the GPUs and nothing it writes or prints. The wait at the end is for the accumulation of the averages and the probes, which a run leaves to run on beside the next step.
    void rehearseStep();

    /**
     * @brief Takes one step of a run and does at it what the configuration asks: the sample of Serie.dat and History.dat, the time average, the progress lines, the checkpoint and the snapshot.
     * @param log The run's log.
     * @param files Where the snapshots go.
     * @param endTime The clock at which the run ends.
     * @return The residuals, if the step measured them.
     */
    std::optional<Residuals<Real>> step(RunLog& log, const FieldFiles<Real>& files, double endTime);

    /// @brief Takes the steps of a run until it is over.
    /// @return How many seconds the steps took.
    double stepToTheEnd(RunLog& log, const FieldFiles<Real>& files);

    /// @brief Does at the step just taken what the configuration asks of the sample, the time average and the progress lines.
    void recordAndReport(RunLog& log, const std::optional<Residuals<Real>>& residuals, double endTime);

    /**
     * @brief Stops the run if the flow has gone bad, which the residuals of a progress report show: every number of the flow turns NaN within a step or two of the first.
     * @param residuals The residuals at the step just taken.
     * @throws std::runtime_error naming the step and the clock, if a residual is not finite.
     */
    void requireFiniteFlow(const Residuals<Real>& residuals) const;

    /// @brief Writes the checkpoint and the snapshot, at the steps where the configuration asks for them.
    void writeCheckpointAndSnapshot(const RunLog& log, const FieldFiles<Real>& files) const;

    /// @return Whether the run ends after the step that has just been taken: when the residuals are small or the end time is reached, as in the original, whose ItMax stops nothing. A step that measured no residuals cannot have converged.
    bool runIsOver(const std::optional<Residuals<Real>>& residuals, double endTime) const;

    /// @return Whether the largest residual is below the threshold. A NaN is below nothing, so a broken run never counts as converged.
    bool converged(const Residuals<Real>& residuals) const;

    /// @brief Writes the checkpoint, which is the instantaneous final state and so comes before the averages replace the flow, the files that end a run and the final report.
    void finishRun(const RunLog& log, const FieldFiles<Real>& files);

    /// @brief Starts the flow from the restart file that the configuration names.
    void startFromRestartFile();

    /// @brief Starts every field as one number, by default a small one, which keeps the first relative residuals finite. A field whose starting value names a file starts from the values of the file instead, and one whose starting value is random from values that are drawn at random.
    void startFresh();

    /// @brief Gives the temperature, the three velocity components and the pressure the values that their starting values in the configuration ask for.
    void startFields();

    /// @brief Makes the ghost layers of the fields that startFresh() filled agree with what it put in.
    void synchStartingFields();

    /// @brief Adds the sample of this step to Serie.dat and History.dat and to the files of the extra probes.
    void recordSerie(RunLog& log);

    /// @brief Says in Conv.out what the run knows at its start: the notes of initialize(), the precision and the cells that the history probes read.
    void reportStartOfRun(const RunLog& log) const;

    /// @brief Says what the flow is before the first step, as the configuration asks: the mesh tables and the first Nusselt number and kinetic energy.
    void reportInitialState(const RunLog& log);

    /// @brief Says the step, the clock and the residuals.
    void reportIteration(const RunLog& log, const Residuals<Real>& residuals, double endTime) const;

    /// @brief Says the Nusselt numbers and the kinetic energy that the run ends with.
    void reportFinal(const RunLog& log);

    /// @brief Says in Conv.out that the run is in single precision, since nothing else in it shows that, and warns of a stop threshold that 32-bit numbers cannot be expected to reach.
    void reportSinglePrecision(const RunLog& log) const;

    /// @brief Says which cell each history probe reads, if there is an extra probe, so that a position that falls between cells can be seen to have landed where it was meant to.
    void reportHistoryProbes(const RunLog& log) const;

    /// @brief Copies the flow from the GPUs once and writes it in each format that the configuration asks for.
    void writeCheckpoint(const RunLog& log) const;

    /**
     * @brief Writes the six field files into a folder named for the step, in eight digits so that the folders sort in time order. A run that resumes continues the count, so it does not write into the folders of the run before it.
     * @param log The run's log.
     * @param files Where the files go.
     * @param stepNumber The number of the step, counted across runs that resume.
     */
    void writeSnapshot(const RunLog& log, const FieldFiles<Real>& files, long long stepNumber) const;

    SimulationConfig config_;
    StaggeredGrid grid_;
    Coefficients<Real> coefficients_;
    Mesh<Real> mesh_;
    DeviceMeshes<Real> deviceMeshes_;
    FlowFields<Real> fields_;
    TimeStepper<Real> stepper_;
    FlowMonitor<Real> monitor_;
    std::optional<ConservationCheck<Real>> conservationCheck_;
    std::optional<TimeAverage<Real>> timeAverage_;
    double elapsedTime_ = 0.0; ///< The clock. Double precision in every run: a single precision clock, adding a small step to a large time, loses a noticeable part of every step.
    int iteration_ = 0;
    long long stepNumberAtStart_ = 0; ///< The clock at the start of run(), divided by the time step and rounded: the number of the step before the first one, which continues the count of a run that resumes.
    std::vector<std::string> startNotes_; ///< What initialize() read from the restart file or the starting value files and changed, for Conv.out.
};

/**
 * @ingroup cfd_solver
 * @brief Runs one simulation start to finish in the precision that the configuration names.
 * @param config The run's configuration; its `precision` chooses between CfdSimulation<double> and CfdSimulation<float>.
 * @throws std::runtime_error if the run cannot be set up, read or written.
 */
void runSimulation(const SimulationConfig& config);

/**
 * @ingroup cfd_solver
 * @brief Rehearses a run: builds what a run builds, sets the starting flow, takes a few steps and times them. Creates no folder and writes no file.
 * @param config The run's configuration; its `precision` chooses between CfdSimulation<double> and CfdSimulation<float>.
 * @param plan How many steps to take, and how many of them to time.
 * @return What was measured, with the seconds that setting up took.
 * @throws std::runtime_error if the run cannot be set up or started, for the reasons that runSimulation() would fail to.
 * @throws std::invalid_argument if the plan is not one that CfdSimulation::timeSteps() accepts.
 */
resource_estimate::SpeedMeasurement measureSpeed(const SimulationConfig& config, const resource_estimate::SpeedPlan& plan);

#endif //CFDSOLVER_CFDSIMULATION_H
