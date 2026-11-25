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
     * @throws std::runtime_error if the configuration asks for an unusable GPU assignment.
     */
    explicit CfdSimulation(SimulationConfig config);

    CfdSimulation(const CfdSimulation&) = delete;
    CfdSimulation& operator=(const CfdSimulation&) = delete;

    /**
     * @brief Sets the starting flow: the original's small constants, or the restart file named by the configuration. Call once, before run().
     * @throws std::runtime_error if the restart file cannot be read, is damaged, or is for another grid and interpolation is not allowed.
     */
    void initialize();

    /**
     * @brief Steps until convergence, the end time or, if the configuration enforces one, the step limit, then writes the final reports and files.
     * @throws std::runtime_error if an output file cannot be written.
     */
    void run();

private:
    /// @brief Why a run ended.
    enum class StopReason { Converged, EndTimeReached, StepLimit };

    Residuals<Real> step(RunLog& log, Real endTime);
    std::optional<StopReason> stopReason(const Residuals<Real>& residuals, Real endTime) const;
    void finishRun(const RunLog& log, const FieldFiles<Real>& files, StopReason reason);
    void startFresh();
    void recordSerie(RunLog& log);
    void reportIteration(const RunLog& log, const Residuals<Real>& residuals, Real endTime) const;
    void reportFinal(const RunLog& log);
    void writeCheckpoint(const RunLog& log) const;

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
    Real elapsedTime_ = Real(0);
    int iteration_ = 0;
    std::vector<std::string> restartNotes_; ///< What initialize() read from the restart file and changed, for Conv.out.
};

#endif //CFDSOLVER_CFDSIMULATION_H
