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

#include "SpeedMeasurement.h"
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
#include "setup/InitialFieldsFile.h"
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

    CfdSimulation(const CfdSimulation&) = delete;
    CfdSimulation& operator=(const CfdSimulation&) = delete;

    /**
     * @brief Sets the starting flow: the restart file named by the configuration, or else the original's small constants, with the fields that the initial fields file sets taken from it. Call once, before run().
     * @throws std::runtime_error if the restart file or the initial fields file cannot be read, is damaged, or is for another grid and interpolation is not allowed.
     */
    void initialize();

    /**
     * @brief Steps until convergence, the end time or, if the configuration enforces one, the step limit, then writes the final reports and files.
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

    /// @return How many steps this object has taken: those of run(), or the warm-up and timed steps of timeSteps().
    int stepsTaken() const { return iteration_; }

private:
    /// @brief Why a run ended.
    enum class StopReason { Converged, EndTimeReached, StepLimit };

    std::optional<Residuals<Real>> advanceFlow(bool makeConservationCheck);
    void rehearseStep();
    std::optional<Residuals<Real>> step(RunLog& log, const FieldFiles<Real>& files, double endTime);
    std::optional<StopReason> stopReason(const std::optional<Residuals<Real>>& residuals, double endTime) const;
    bool converged(const Residuals<Real>& residuals) const;
    void finishRun(const RunLog& log, const FieldFiles<Real>& files, StopReason reason);
    void startFresh();
    void noteInitialFieldsFile(const initial_fields_file::Contents<Real>& file);
    void recordSerie(RunLog& log);
    void reportIteration(const RunLog& log, const Residuals<Real>& residuals, double endTime) const;
    void reportFinal(const RunLog& log);
    void reportSinglePrecision(const RunLog& log) const;
    void reportHistoryProbes(const RunLog& log) const;
    void writeCheckpoint(const RunLog& log) const;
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
    std::vector<std::string> startNotes_; ///< What initialize() read from the restart file or the initial fields file and changed, for Conv.out.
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
