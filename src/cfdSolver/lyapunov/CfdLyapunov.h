/**
 * @file CfdLyapunov.h
 * @ingroup cfd_solver
 * @brief The Lyapunov exponents and the Kaplan-Yorke dimension of a configured run, measured through CfdTimeSequence, for a file that gives the settings of lyapunov_exponents;
 * a rehearsal of the measurement that times its steps, and the words it prints.
 */

#ifndef CFDSOLVER_CFDLYAPUNOV_H
#define CFDSOLVER_CFDLYAPUNOV_H

#include <algorithm>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

#include "LyapunovPlan.h"
#include "src/cfdSolver/config/SimulationConfig.h"
#include "src/cfdSolver/resources/SpeedMeasurement.h"

/**
 * @ingroup cfd_solver
 * @brief What a measurement found.
 */
struct LyapunovResult {
    size_t stateSize;              ///< The numbers in a state of the flow.
    double timeMeasured;           ///< The simulated time the exponents are averaged over: the intervals taken times steps per interval times the time step.
    std::vector<double> exponents; ///< Per unit of simulated time, in the order of the perturbations: largest first once the run has settled.
    double dimension;              ///< The Kaplan-Yorke dimension of the exponents; as many as there are exponents if their sum is not negative, which makes it a lower bound.
    size_t intervalsTaken;         ///< The intervals that the exponents are averaged over: all that the plan asks for, or fewer if the estimates settled first.
    std::vector<double> spread;    ///< For each exponent, the largest of its latest estimates less the smallest; empty if the measurement did not compare estimates.
    std::vector<bool> settled;     ///< For each exponent, whether its latest estimates differ by less than the tolerance of the plan; empty if the measurement did not compare estimates.

    /// @return Whether the measurement compared estimates, so that `spread` and `settled` say something.
    bool comparedEstimates() const { return !settled.empty(); }

    /// @return Whether the measurement compared estimates and the exponent at `index`, counting from zero, did not settle; false if it did not compare them, since nothing is then known.
    bool isUnsettled(size_t index) const { return comparedEstimates() && !settled.at(index); }

    /// @return Whether the measurement compared estimates and some exponent did not settle, which leaves the Kaplan-Yorke dimension, which is found from them, unsettled too.
    bool anyUnsettled() const { return std::find(settled.begin(), settled.end(), false) != settled.end(); }

    /// @return The names of the exponents that did not settle, such as "lambda 1" and "lambda 3", in their order; none if all settled or the measurement did not compare estimates.
    std::vector<std::string> unsettledNames() const {
        std::vector<std::string> names;
        for (size_t index = 0; index < exponents.size(); ++index)
            if (isUnsettled(index)) names.push_back("lambda " + std::to_string(index + 1));
        return names;
    }
};

/**
 * @ingroup cfd_solver
 * @brief What a measurement tells while it goes, so that someone who waits for it can read how far it has got.
 *
 * The warm-up is told after every `everyIntervals * stepsPerInterval` steps, and the intervals after every `everyIntervals` of them. Telling makes the program wait for the GPUs and read a few numbers
 * from them, so `everyIntervals` should not be 1 for a measurement of short intervals.
 */
struct LyapunovProgress {
    size_t everyIntervals;                                                                     ///< The intervals between the tellings; at least 1.
    std::function<void(size_t)> warmedUp;                                                      ///< Given the warm-up steps taken so far.
    std::function<void(size_t, const std::vector<double>&, double)> measured;                  ///< Given the intervals done, the exponents that they give, and the Kaplan-Yorke dimension of those exponents.
};

/**
 * @ingroup cfd_solver
 * @brief Measures the largest Lyapunov exponents of the flow that a configuration describes, and their Kaplan-Yorke dimension, in the configuration's precision.
 *
 * The flow starts where a run of the configuration starts, from its restart file if it names one. The exponents are those of the time step of the configuration, per unit of
 * simulated time, found with LyapunovExponent on a CfdTimeSequence; or, if the configuration lists the GPU of each engine (program.use_gpus, for one run), on a CfdEngines,
 * which shares the paths of the measurement between a solver on each of those GPUs. If the plan takes some of its warm-up steps in single precision, warmedUpInSinglePrecision() takes them
 * first and the solver of the measurement takes the rest from the flow that it leaves.
 * @param config The configuration, already read; every field must be on one GPU, unless it lists the GPUs of the engines, which place the fields themselves.
 * @param plan What to measure.
 * @return The exponents, largest first, and the dimension.
 * @throws std::invalid_argument if the plan is not usable, or the fields are on more than one GPU and the GPUs of the engines are not listed.
 * @throws std::runtime_error if the flow cannot be set up or started, this computer lacks a GPU of an engine, or an exponent is not finite.
 */
LyapunovResult measureLyapunov(const SimulationConfig& config, const LyapunovPlan& plan);

/**
 * @ingroup cfd_solver
 * @brief Measures as the other measureLyapunov() does, and tells `progress` how far it has got while it goes. The result is what the other gives.
 * @param config The configuration, already read; as for the other measureLyapunov().
 * @param plan What to measure.
 * @param progress Told the warm-up and the intervals; its callbacks run on the thread that measures, and what they throw ends the measurement and is thrown from here.
 * @return The exponents, largest first, and the dimension.
 * @throws std::invalid_argument as the other measureLyapunov(), and if progress.everyIntervals is 0.
 * @throws std::runtime_error as the other measureLyapunov().
 */
LyapunovResult measureLyapunov(const SimulationConfig& config, const LyapunovPlan& plan, const LyapunovProgress& progress);

/**
 * @ingroup cfd_solver
 * @brief Takes the start-up of a configuration, which measureLyapunov() takes before the warm-up: a solver at the time step of the start-up starts the flow as a run does and steps it for the time
 * of the start-up, and is gone when this returns, so that the solver that comes next is built where it was.
 * @tparam Real The type of the numbers of the configuration: float or double.
 * @param config The configuration, in numbers of type `Real`.
 * @return The flow after the start-up, in the order of a state; nothing if `config` has no start-up.
 * @throws std::runtime_error if the flow is not finite after a stretch of the start-up.
 */
template<typename Real>
std::vector<Real> startedUpFlow(const SimulationConfig& config);

/**
 * @ingroup cfd_solver
 * @brief Takes the warm-up steps that a plan takes in single precision, which measureLyapunov() takes before the others: a solver of the configuration with its numbers in single precision is built
 * on the first GPU of the measurement, starts the flow as a run does, and steps it; it is gone when this returns, so that the solver of the measurement is built where it was.
 * @tparam Real The type of the numbers that the flow is returned in, which is that of the configuration: float or double.
 * @param config The configuration, in the precision of the run, which the solver in single precision is made from.
 * @param plan What is asked: the steps in single precision, and the steps of an interval, which with progress->everyIntervals set the stretches that the steps are taken in.
 * @param progress Told the steps taken so far after each stretch, counting from none, if it is not null; its callbacks run on the thread that calls this.
 * @return The flow after the steps, in the order of a state, converted to `Real`; nothing if the plan takes none.
 * @throws std::runtime_error as measureLyapunov().
 */
template<typename Real>
std::vector<Real> warmedUpInSinglePrecision(const SimulationConfig& config, const LyapunovPlan& plan, const LyapunovProgress* progress);

/**
 * @ingroup cfd_solver
 * @brief Rehearses a measurement: builds what a measurement builds, starts the flow, takes a few steps of a path the way the measurement takes them, and times them. Writes nothing.
 *
 * Each timed step is one step of the time scheme in the solver (CfdTimeSequence::takeStepInTheSolver()), with no copy in or out: the measurement copies a path into the solver and out of it
 * once at every interval, and neither that nor the orthonormalization at the end of each interval is timed. For a configuration that lists the GPUs of the engines every engine is built, so that the setting up is as long as the
 * measurement's and the memory is as the measurement needs it, and the steps timed are the first engine's, which stands for the others. If the configuration takes some of the warm-up
 * steps in single precision, the same is done in single precision too, and the result holds that rehearsal as inSinglePrecision.
 * @param config The configuration, already read; every field must be on one GPU, unless it lists the GPUs of the engines.
 * @param plan How many steps to take, and how many of them to time.
 * @return What was measured, with the seconds that setting up took.
 * @throws std::invalid_argument if the plan is not one that resource_estimate::timeSteps() accepts, or the fields are on more than one GPU and the GPUs of the engines are not listed.
 * @throws std::runtime_error if the flow cannot be set up or started, or this computer lacks a GPU of an engine.
 */
resource_estimate::SpeedMeasurement measureLyapunovSpeed(const SimulationConfig& config, const resource_estimate::SpeedPlan& plan);

/// @ingroup cfd_solver
/// @param plan What is asked.
/// @param engines How many solvers share the paths of the measurement; one if the configuration does not list the GPU of each engine.
/// @return What the cfdSolver program says before it starts to measure: how many steps of the solver the measurement takes, at most if the plan ends it when its estimates settle, and, for
/// several engines, how long it takes in steps, because they step at the same time.
std::string announceLyapunov(const LyapunovPlan& plan, size_t engines);

/// @ingroup cfd_solver
/// @param result What was measured.
/// @param plan What was asked.
/// @return The sentence that says which exponents of `result` did not settle in the intervals that it took, by how much their latest estimates still differ, and that neither they nor the
/// dimension are to be relied on; empty if every exponent settled, or the plan has no rule on when they settle, so that nothing is known of it.
std::string unsettledSentence(const LyapunovResult& result, const LyapunovPlan& plan);

/// @ingroup cfd_solver
/// @param config The configuration that the flow comes from.
/// @return What the cfdSolver program says of the start-up before it measures: its steps and its time step and time, which neither the warm-up nor the steps of the measurement count, with a line break after; nothing if there is no start-up.
std::string announceStartUp(const SimulationConfig& config);

/// @ingroup cfd_solver
/// @param progressFile The file that the progress of the measurement is written to, as the person is to name it; empty if none is written.
/// @param everyIntervals The intervals between the lines of that file.
/// @return What the program says of what it tells while it measures: where the progress goes and how often, and that nothing else is printed until it is done; or only that nothing is.
std::string tellingWhileMeasuring(const std::string& progressFile, size_t everyIntervals);

/**
 * @ingroup cfd_solver
 * @param result What was measured.
 * @param plan What was asked.
 * @param config The configuration that the flow came from.
 * @param configPath The file that gave the configuration, for the first line.
 * @return What the cfdSolver program prints when it has measured: the run, the exponents, and the dimension with what it can and cannot be taken to say.
 */
std::string renderLyapunov(const LyapunovResult& result, const LyapunovPlan& plan, const SimulationConfig& config, const std::string& configPath);

/**
 * @ingroup cfd_solver
 * @param results What each run found, in the order of the runs; at least two, all of them for the same plan.
 * @param config The configuration of the file, which says how the runs differ.
 * @param configPath The file that gave the configuration, for the first line.
 * @return What the cfdSolver program prints after the last of several runs: how the runs differ, a table of the dimension and the exponents of each run, and their mean and
 * standard deviation over the runs, which divides by the number of runs. The dimension of a run that is only a lower bound makes the mean one too, and leaves no standard deviation.
 */
std::string renderLyapunovRuns(const std::vector<LyapunovResult>& results, const SimulationConfig& config, const std::string& configPath);

#endif //CFDSOLVER_CFDLYAPUNOV_H
