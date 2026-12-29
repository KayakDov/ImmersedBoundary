/**
 * @file SpeedMeasurement.h
 * @ingroup cfd_solver
 * @brief What a rehearsal of a run measured, and how a file that says "check_settings" (program.what_to_do_with_this_file) reports it.
 *
 * The settings say how many time steps a run takes (ResourceEstimate.h) but not how long they take, which depends on the GPU and on the grid. A rehearsal
 * builds everything a run builds, takes a few steps and times them; this file holds the loop that times the steps, the numbers it produces and the text that turns them into a
 * projection for the whole run, or for the measurement of the Lyapunov exponents that a file asks for by giving the settings of lyapunov_exponents. Nothing here needs a GPU: the
 * rehearsals themselves are in CfdSimulation.h and CfdLyapunov.h.
 */

#ifndef CFDSOLVER_SPEEDMEASUREMENT_H
#define CFDSOLVER_SPEEDMEASUREMENT_H

#include <chrono>
#include <functional>
#include <memory>
#include <string>

#include "ResourceEstimate.h"
#include "src/cfdSolver/config/SimulationConfig.h"

namespace resource_estimate {

/**
 * @ingroup cfd_solver
 * @brief How much stepping a rehearsal does.
 */
struct SpeedPlan {
    int warmUpSteps;         ///< Steps taken before the timing starts, which take up what the GPU's libraries do only once: loading kernels and allocating workspaces.
    int fewestTimedSteps;    ///< Timed steps taken however long they take.
    int mostTimedSteps;      ///< Timed steps taken at most, however short they are.
    double secondsToSpend;   ///< Once the timed steps have taken this long, and there are `fewestTimedSteps` of them, the timing stops.
};

/**
 * @ingroup cfd_solver
 * @brief What a rehearsal measured.
 */
struct SpeedMeasurement {
    double setupSeconds = 0;         ///< Building the mesh, the fields and the solvers, and setting the starting flow: what a run does once before its first step.
    int warmUpSteps = 0;             ///< The steps taken before the timing started.
    int timedSteps = 0;              ///< The steps that were timed.
    double secondsPerStep = 0;       ///< The mean time of a timed step.
    double fastestStepSeconds = 0;   ///< The shortest timed step.
    double slowestStepSeconds = 0;   ///< The longest timed step.
    Precision precision = Precision::Double; ///< The precision of the numbers that the steps were taken in, which is the run's.

    /// What a rehearsal of the same measurement in single precision measured, for the warm-up steps that the measurement takes there; absent when it takes none.
    std::shared_ptr<const SpeedMeasurement> inSinglePrecision;
};

/// @return The precision of numbers of type `Real`, which a measurement records.
template<typename Real>
constexpr Precision precisionOfNumbers() { return sizeof(Real) == sizeof(float) ? Precision::Single : Precision::Double; }

/**
 * @param plan How much stepping the rehearsal does.
 * @param timedSteps How many steps have been timed so far.
 * @param secondsTimed How long those steps took together.
 * @return Whether another step is to be timed: never once `plan.mostTimedSteps` have been, and until `plan.fewestTimedSteps` have been and the timed steps have used up `plan.secondsToSpend`.
 */
bool anotherStepIsToBeTimed(const SpeedPlan& plan, int timedSteps, double secondsTimed);

/**
 * @brief Takes the warm-up steps of a plan, and then times steps until the plan says to stop.
 * @param plan How many steps to take, and how many of them to time.
 * @param precision The precision of the numbers that the steps are taken in, which the result records.
 * @param step Takes one step and returns when every GPU is idle, so that the clock can be read.
 * @return The times of the steps; `setupSeconds` is left at zero for the caller, who knows how long setting up took.
 * @throws std::invalid_argument if the plan asks for no timed step, or for fewer at most than at least, or for a negative number of steps or seconds; no step is taken then.
 */
SpeedMeasurement timeSteps(const SpeedPlan& plan, Precision precision, const std::function<void()>& step);

/// @return The seconds from `started` until now.
double secondsSince(std::chrono::steady_clock::time_point started);

/// @return `measurement` with `setupSeconds` as the time that building the mesh, the fields and the solvers and setting the starting flow took, which its timed steps do not include.
SpeedMeasurement withSetupSeconds(SpeedMeasurement measurement, double setupSeconds);

/**
 * @param seconds A length of time.
 * @return It as a person reads it, with three significant digits: "512 ms", "51.2 s", "4.5 min", "3.2 h", "2.1 days".
 */
std::string humanDuration(double seconds);

/**
 * @brief Projects a rehearsal onto a whole run, or onto the whole measurement of the Lyapunov exponents when the estimate has one.
 * @param measurement What the rehearsal measured.
 * @param estimate What the run or the measurement needs, whose `steps` is the number of steps to project to.
 * @param config The run's configuration, which says what the timed steps left out.
 * @return The text that a file that says "check_settings" prints after what the run needs, ending in a newline.
 */
std::string renderSpeed(const SpeedMeasurement& measurement, const Estimate& estimate, const SimulationConfig& config);

} // namespace resource_estimate

#endif //CFDSOLVER_SPEEDMEASUREMENT_H
