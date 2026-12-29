/**
 * @file LyapunovPlan.h
 * @ingroup cfd_solver
 * @brief What a measurement of the Lyapunov exponents is asked to do, which the settings of lyapunov_exponents give. Nothing here needs a GPU.
 */

#ifndef CFDSOLVER_LYAPUNOVPLAN_H
#define CFDSOLVER_LYAPUNOVPLAN_H

#include <cstddef>
#include <string>

#include "EngineShares.h"
#include "src/cfdSolver/config/SimulationConfig.h"

/**
 * @ingroup cfd_solver
 * @brief What a measurement of the exponents is asked to do. No member has a default: how long a measurement must be, and how small its perturbations, depends on the flow,
 * and only the person who asks knows.
 */
struct LyapunovPlan {
    size_t numExponents;     ///< How many of the largest exponents to find.
    size_t numIntervals;     ///< The intervals the run is cut into; each ends with the orthonormalization of the perturbations.
    size_t stepsPerInterval; ///< Time steps of the configuration in one interval.
    double epsilon;          ///< The length of each perturbation in the Euclidean norm over every number of the state.
    size_t warmupSteps;      ///< Steps that the unperturbed path takes first, to reach the part of the flow the exponents are wanted for; the time they take is not measured.
    size_t singlePrecisionWarmupSteps; ///< Of those, the steps that it takes first in single precision, before the rest and the measurement are taken in the precision of the run; 0 for none, and at most warmupSteps.

    /**
     * @param settings The settings of lyapunov_exponents that a configuration gives.
     * @return The plan that they ask for.
     * @throws std::invalid_argument if a setting is null, a count is negative, or the plan is not usable.
     */
    static LyapunovPlan from(const LyapunovSettings& settings);

    /// @throws std::invalid_argument if the plan asks for no exponent, no interval or no step in an interval, for perturbations whose length is not a positive number, or for more warm-up steps in single precision than warm-up steps.
    void requireUsable() const;

    /// @return The warm-up steps that are taken in the precision of the run, after those that are taken in single precision.
    size_t warmupStepsInThePrecisionOfTheRun() const { return warmupSteps - singlePrecisionWarmupSteps; }

    /// @return What to say after the count of the warm-up steps of how they are taken: nothing if they are all taken in the precision of the run, or ", the first N of them in single precision".
    std::string inSinglePrecisionNote() const;

    /**
     * @param engines How many solvers share the paths; at least one.
     * @return The steps that the busiest of them takes: the warm-up, which the first takes alone, and in every interval the steps of the paths that the busiest has, of the unperturbed path
     * and of each perturbed path (engine_shares). The engines step at the same time, so a measurement takes this many times the time of one step.
     * @throws std::invalid_argument if there is no engine.
     */
    size_t solverStepsOn(size_t engines) const { return warmupSteps + engine_shares::mostPathsOfAnEngine(numExponents + 1, engines) * numIntervals * stepsPerInterval; }

    /// @return The steps that one solver takes in all: the warm-up, and in every interval the steps of the unperturbed path and of each perturbed path. A measurement on one GPU takes this many times the time of one step.
    size_t solverSteps() const { return solverStepsOn(1); }

    /**
     * @return How many states a measurement keeps on the GPU beside the solver's own memory: the point it starts from, and the columns of the workspace that LyapunovExponent asks for, which
     * are one for the unperturbed path and two for each exponent, its perturbed path and its deviation.
     */
    size_t statesHeld() const { return 2 + 2 * numExponents; }
};


#endif //CFDSOLVER_LYAPUNOVPLAN_H
