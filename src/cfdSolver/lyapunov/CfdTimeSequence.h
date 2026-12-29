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
 * GPU that holds the fields. nextPoint() sets the solver's fields to the point it is given, takes one time step of the configuration, and copies the flow back out; advancePoint() does
 * the same for any number of steps, and copies the flow in and out once for all of them, which is what a path of a measurement uses.
 *
 * The configuration is read once, by the caller, and this object is built from what was read.
 *
 * Unlike a sequence of the ODE module, this one is not stateless: it owns the solver, and every path that walks it uses the solver's fields in turn. Paths may be interleaved,
 * as LyapunovExponent interleaves them, because each call sets the fields afresh; but two threads must not step it at once. Every call waits for the GPU, so that the next
 * path finds the fields as it expects. The step needs no scratch, so scratchColumns() is zero.
 *
 * Nothing makes a point that is not a state of the solver one: a perturbed point is stepped as it is, and the step's projection removes the part of the perturbation that
 * is not divergence free during the first step. A measurement that perturbs the state therefore has a first interval that is a little shorter than the others.
 *
 * The pressure is only defined up to a constant, which no step changes: a constant added to the pressure stays in the state for ever, and a measurement that let it into a
 * deviation would count it as a direction that neither grows nor shrinks, an exponent of zero that the flow does not have. projection() takes the mean out of the pressure of every
 * deviation that a measurement forms, which leaves the exponents of the flow alone.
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
     * @brief Sets the solver's starting flow as a run would, from the restart file, the initial fields file or the constants of the configuration. Call once.
     * @throws std::runtime_error if the restart file or the initial fields file cannot be read, is damaged, or is for another grid.
     */
    void startFlow() { simulation_.initialize(); }

    /**
     * @brief Starts the flow, as startFlow() does, and copies it into a point. Call once.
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

    /**
     * @brief Takes `steps` time steps of the configuration from a point, in place. The call waits for the GPU.
     *
     * The point goes into the solver's fields once, the solver takes every step with the flow where the last step left it, and the flow comes out once, where `steps` calls of
     * nextPoint() copy the state in and out of the fields at every step. The point that results is the same, since what comes out of the fields is what goes back in; the copies, which
     * move the whole state, and the waits for them are not made between the steps.
     * @param point The state to step, on this sequence's GPU; advanced in place.
     * @param steps How many steps to take; none leaves the point as it is, and the solver untouched.
     * @param hand Carries the copy in and the copy out; it is on this sequence's GPU.
     * @param scratch Not used.
     * @throws std::invalid_argument if the point does not have stateSize() numbers.
     */
    void advancePoint(Vec<Real> point, size_t steps, Handle& hand, Mat<Real> scratch) const override;

    /**
     * @brief Takes one time step of the flow that the solver holds, with no copy in or out. The call waits for the GPU.
     *
     * Call after startFlow(), startingPoint() or a copy of a point into the solver. It is the step that advancePoint() repeats, and the one that a rehearsal of a measurement times.
     */
    void takeStepInTheSolver() const { simulation_.takeBareStep(); }

protected:
    /**
     * @brief Takes the mean out of the pressure of a deviation from a state, in place, and leaves every other number of it as it is; see the class comment.
     * @param deviation stateSize() numbers on this sequence's GPU.
     * @param hand Carries the work, and is waited for before the call returns; it is on this sequence's GPU.
     * @throws std::invalid_argument if the deviation does not have stateSize() numbers.
     */
    void projection(Vec<Real>& deviation, Handle& hand) const override;

private:
    GpuIndex gpu_;
    mutable CfdSimulation<Real> simulation_;

    /// @brief Sets the solver's fields to `point` and waits for the copy.
    void copyIntoTheSolver(const Vec<Real>& point, Handle& hand) const;

    /// @brief Copies the flow that the solver holds into `point` and waits for the copy.
    void copyOutOfTheSolver(Vec<Real> point, Handle& hand) const;
};

#endif //CFDSOLVER_CFDTIMESEQUENCE_H
