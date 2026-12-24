/**
 * @file CfdTimeSequence.h
 * @ingroup cfd_solver
 * @brief The solver's time step as a TimeSequence, so that LyapunovExponent and AttractorDim can measure the flow.
 */

#ifndef CFDSOLVER_CFDTIMESEQUENCE_H
#define CFDSOLVER_CFDTIMESEQUENCE_H

#include "src/cfdSolver/CfdSimulation.h"
#include "ODE/TimeSequence.h"

/**
 * @ingroup cfd_solver
 * @brief A run of the solver seen as a map from one state to the next.
 *
 * The state is the flow between steps: the nine arrays of FlowFields::stateFields() one after the other, which is what a checkpoint holds, as stateSize() numbers on the
 * GPU that holds the fields. nextPoint() sets the solver's fields to the point it is given, takes one time step of the configuration, and copies the flow back out.
 *
 * The configuration is read once, by the caller, and this object is built from what was read.
 *
 * Unlike a sequence of the ODE module, this one is not stateless: it owns the solver, and every path that walks it uses the solver's fields in turn. Paths may be interleaved,
 * as LyapunovExponent interleaves them, because each step sets the fields afresh; but two threads must not step it at once. Every step waits for the GPU, so that the next
 * path finds the fields as it expects. The step needs no scratch, so scratchColumns() is zero.
 *
 * Nothing makes a point that is not a state of the solver one: a perturbed point is stepped as it is, and the step's projection removes the part of the perturbation that
 * is not divergence free during the first step. A measurement that perturbs the state therefore has a first interval that is a little shorter than the others.
 * @tparam Real Floating-point type; the same as the configuration's `precision` for a run that is to match the solver's own.
 */
template<typename Real>
class CfdTimeSequence : public TimeSequence<Real> {
public:
    /**
     * @brief Builds the solver from a configuration that has already been read.
     * @param config The run's configuration. Every field must be on one GPU, and a restart file or an initial fields file, if it names one, is read by startingPoint().
     * @throws std::invalid_argument if the fields are on more than one GPU.
     * @throws std::runtime_error if the configuration puts a field on a GPU that this computer lacks.
     */
    explicit CfdTimeSequence(const SimulationConfig& config);

    /// @return How many numbers a point has; the length of every Vec that this sequence is given.
    size_t stateSize() const { return simulation_.stateSize(); }

    /// @return The GPU that holds the fields, and where every handle and array that this sequence is given must be.
    GpuIndex gpuIndex() const { return gpu_; }

    /**
     * @brief Sets the solver's starting flow as a run would, from the restart file, the initial fields file or the constants of the configuration, and copies it into a point. Call once.
     * @param point stateSize() numbers on this sequence's GPU, completely overwritten.
     * @param hand Carries the copy; the call waits for it.
     * @throws std::runtime_error if the restart file or the initial fields file cannot be read, is damaged, or is for another grid.
     */
    void startingPoint(Vec<Real> point, Handle& hand);

    /**
     * @brief Takes one time step of the configuration from a point. The call waits for the GPU.
     * @param currentPoint The state to step from, on this sequence's GPU; not modified.
     * @param nextPoint Where the state after the step goes; may be the same storage as `currentPoint`.
     * @param hand Carries the copies in and out; it is on this sequence's GPU.
     * @param scratch Not used.
     * @throws std::invalid_argument if a point does not have stateSize() numbers.
     */
    void nextPoint(const Vec<Real>& currentPoint, Vec<Real> nextPoint, Handle& hand, Mat<Real> scratch) const override;

private:
    GpuIndex gpu_;
    mutable CfdSimulation<Real> simulation_;
};

#endif //CFDSOLVER_CFDTIMESEQUENCE_H
