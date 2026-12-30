/**
 * @file LyapunovPlan.h
 * @ingroup cfd_solver
 * @brief What a measurement of the Lyapunov exponents is asked to do, which the settings of lyapunov_exponents give. Nothing here needs a GPU.
 */

#ifndef CFDSOLVER_LYAPUNOVPLAN_H
#define CFDSOLVER_LYAPUNOVPLAN_H

#include <cstddef>
#include <optional>
#include <string>

#include "EngineShares.h"
#include "ODE/SettledEstimates.h"
#include "src/cfdSolver/config/SimulationConfig.h"

/**
 * @ingroup cfd_solver
 * @brief What a measurement of the exponents is asked to do. No member has a default: how long a measurement must be, and how small its perturbations, depends on the flow,
 * and only the person who asks knows. The one member that may be left out is `settling`, and leaving it out is the plain request to take every interval.
 * The number of intervals is numerics.total_time over the time of an interval, and the tolerance of `settling` is numerics.stop_early_when_largest_residual_is_below.
 */
struct LyapunovPlan {
    size_t numExponents;     ///< How many of the largest exponents to find.
    size_t numIntervals;     ///< The most intervals the run is cut into, which it takes all of unless `settling` ends it sooner; each ends with the orthonormalization of the perturbations.
    size_t stepsPerInterval; ///< Time steps of the configuration in one interval.
    double epsilon;          ///< The length of each perturbation in the Euclidean norm over every number of the state.
    size_t warmupSteps;      ///< Steps that the unperturbed path takes first, to reach the part of the flow the exponents are wanted for; the time they take is not measured.
    size_t singlePrecisionWarmupSteps; ///< Of those, the steps that it takes first in single precision, before the rest and the measurement are taken in the precision of the run; 0 for none, and at most warmupSteps.
    std::optional<SettlingRule> settling; ///< When the estimates have settled, which ends the measurement before its last interval, and what says which exponents have not; absent to take every interval and say nothing of settling.

    /**
     * @param config A configuration that gives the settings of lyapunov_exponents; it also gives the intervals, as its total time over the time of an interval, and the tolerance of the estimates.
     * @return The plan that it asks for.
     * @throws std::invalid_argument if a setting is null, a count is negative, the total time is not a whole number of intervals, or the plan is not usable.
     */
    static LyapunovPlan from(const SimulationConfig& config);

    /// @throws std::invalid_argument if the plan asks for no exponent, no interval or no step in an interval, for perturbations whose length is not a positive number, for more warm-up steps in single precision than warm-up steps, or
    /// for a rule on when the estimates have settled that cannot be used or needs more intervals before every estimate is there than the plan has.
    void requireUsable() const;

    /// @return The warm-up steps that are taken in the precision of the run, after those that are taken in single precision.
    size_t warmupStepsInThePrecisionOfTheRun() const { return warmupSteps - singlePrecisionWarmupSteps; }

    /// @return What to say after the count of the warm-up steps of how they are taken: nothing if they are all taken in the precision of the run, or ", the first N of them in single precision".
    std::string inSinglePrecisionNote() const;

    /// @return "at most " for a plan that ends the measurement early when its estimates settle, so that the steps, intervals and time said of it are the most that it takes; nothing for a plan that takes every interval.
    std::string atMostIfItMayEndEarly() const { return settling ? "at most " : ""; }

    /// @return When the measurement ends before its last interval, in words that follow "it ends sooner if": "the latest 10 estimates of every exponent, kept every 100 intervals, differ by less than 0.001"; nothing if the plan has no rule.
    std::string endsSoonerWhenWords() const;

    /// @return The sentence that says that the measurement ends sooner, and when, with a space before it; nothing if the plan has no rule.
    std::string endsSoonerSentence() const;

    /**
     * @param engines How many solvers share the paths; at least one.
     * @return The steps that the busiest of them takes: the warm-up, which the first takes alone, and in every interval the steps of the paths that the busiest has, of the unperturbed path
     * and of each perturbed path (engine_shares). The engines step at the same time, so a measurement takes this many times the time of one step.
     * @throws std::invalid_argument if there is no engine.
     */
    size_t solverStepsOn(size_t engines) const { return warmupSteps + engine_shares::mostPathsOfAnEngine(numExponents + 1, engines) * numIntervals * stepsPerInterval; }

    /// @return The most steps that one solver takes in all: the warm-up, and in every interval the steps of the unperturbed path and of each perturbed path. A measurement on one GPU takes this many times the time of one step, or fewer if it ends early.
    size_t solverSteps() const { return solverStepsOn(1); }

    /**
     * @return How many states a measurement keeps on the GPU beside the solver's own memory: the point it starts from, and the columns of the workspace that LyapunovExponent asks for, which
     * are one for the unperturbed path and two for each exponent, its perturbed path and its deviation.
     */
    size_t statesHeld() const { return 2 + 2 * numExponents; }
};


#endif //CFDSOLVER_LYAPUNOVPLAN_H
