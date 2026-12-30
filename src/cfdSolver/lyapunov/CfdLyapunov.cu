/**
 * @file CfdLyapunov.cu
 * @ingroup cfd_solver
 * @brief Implementation of measureLyapunov().
 */

#include "CfdLyapunov.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

#include "CfdEngines.h"
#include "CfdTimeSequence.h"
#include "ODE/AttractorDim.h"
#include "ODE/LyapunovExponent.h"
#include "deviceArrays/headers/Handles.h"

namespace {

/// @return The solver that takes the paths of a measurement: one on the GPU that the gpu settings name, or, if the configuration lists the GPU of each engine, an engine on each of them.
template<typename Real>
std::unique_ptr<CfdTimeSequence<Real>> sequenceOf(const SimulationConfig& config) {
    if (config.lyapunov.gpuOfEachEngine) return std::make_unique<CfdEngines<Real>>(config);
    return std::make_unique<CfdTimeSequence<Real>>(config);
}

/// @return The starting point of `sequence`, in an array on `hand`'s GPU.
template<typename Real>
Vec<Real> startOf(CfdTimeSequence<Real>& sequence, Handle& hand) {
    Vec<Real> point = Vec<Real>::create(sequence.stateSize(), hand);
    sequence.startingPoint(point, hand);
    return point;
}

/// @return The point that a flow starts from, in an array on `hand`'s GPU: the flow that `before` holds, if something has stepped the flow already, which the start-up and the warm-up steps in
/// single precision do, and otherwise the starting point of `sequence`. The flow of `sequence` is started either way.
template<typename Real>
Vec<Real> startingPointAfter(CfdTimeSequence<Real>& sequence, Handle& hand, const std::vector<Real>& before) {
    if (before.empty()) return startOf(sequence, hand);
    sequence.startFlow();
    return Vec<Real>::create(before, hand);
}

/// @return What `progress` is to be told, as LyapunovExponent tells it, for exponents of type `Real`: the warm-up steps counted from `warmupStepsBefore`, which others took before, and the exponents and their dimension in doubles.
template<typename Real>
LyapunovObserver<Real> observerOf(const LyapunovProgress& progress, size_t warmupStepsBefore) {
    return {progress.everyIntervals, [&progress, warmupStepsBefore](size_t taken) { progress.warmedUp(warmupStepsBefore + taken); },
            [&progress](size_t intervalsDone, const std::vector<Real>& exponents) {
                progress.measured(intervalsDone, std::vector<double>(exponents.begin(), exponents.end()), static_cast<double>(AttractorDim<Real>::kaplanYorke(exponents)));
            }};
}

/// @return The rule of `plan` for when the estimates have settled, to give to the measurement; none if the plan has no rule, which takes every interval.
const SettlingRule* ruleOf(const LyapunovPlan& plan) { return plan.settling ? &*plan.settling : nullptr; }

/// @return The estimate of the exponents of the flow from `start`, which has taken the warm-up steps that `plan` takes in single precision, that `plan` asks for, per unit of time, largest first, told to `progress` if there is one; `timeStep` is the time that one step takes. The estimate says which exponents settled if `plan` has a rule.
template<typename Real>
LyapunovEstimate<Real> estimateFrom(const LyapunovExponent<Real>& lyapunov, const Vec<Real>& start, const LyapunovPlan& plan, Real timeStep, const LyapunovProgress* progress) {
    const Real epsilon = static_cast<Real>(plan.epsilon);
    const size_t warmup = plan.warmupStepsInThePrecisionOfTheRun();
    if (!progress) return lyapunov.measure(start, plan.numIntervals, plan.stepsPerInterval, epsilon, timeStep, warmup, euclideanNorm<Real>(), nullptr, ruleOf(plan));
    const LyapunovObserver<Real> observer = observerOf<Real>(*progress, plan.singlePrecisionWarmupSteps);
    return lyapunov.measure(start, plan.numIntervals, plan.stepsPerInterval, epsilon, timeStep, warmup, euclideanNorm<Real>(), &observer, ruleOf(plan));
}

/// @return The steps that the warm-up in single precision takes between two tellings of `progress`: as many as `everyIntervals` intervals take, or all of them in one stretch if nothing is told.
size_t stretchOfTheSinglePrecisionWarmUp(const LyapunovPlan& plan, const LyapunovProgress* progress) {
    return progress ? progress->everyIntervals * plan.stepsPerInterval : plan.singlePrecisionWarmupSteps;
}

/// @throws std::runtime_error if `point`, the flow of the measurement after `taken` steps of its `stage`, is not finite: a flow that blows up does this, and nothing measured from it means anything.
template<typename Real>
void requireFiniteAfter(const char* stage, size_t taken, const Vec<Real>& point, Handle& hand) {
    const Real length = euclideanLengthOnTheHost(point, Singleton<Real>::create(hand), hand);
    if (std::isfinite(length)) return;
    throw std::runtime_error("The flow is not finite after " + std::to_string(taken) + " steps of the " + stage + ": its length is " + std::to_string(length) + ". The measurement is stopped, since nothing "
                             "computed from here on means anything. A time step that is too large for the flow does this; numerics.start_up_time_step_size and numerics.start_up_total_time take the first "
                             "stretch of the flow at a smaller one.");
}

/// @brief Advances `point`, in place, by `steps` steps of `sequence`, which come after the `takenBefore` steps that the `stage` has taken, and looks at whether the flow is finite after every kMostWarmUpStepsBetweenLooks of them.
template<typename Real>
void advanceAndLook(const CfdTimeSequence<Real>& sequence, Vec<Real> point, Handle& hand, size_t steps, const char* stage, size_t takenBefore) {
    for (size_t done = 0; done < steps;) {
        const size_t some = std::min(kMostWarmUpStepsBetweenLooks, steps - done);
        sequence.advancePoint(point, some, hand, Mat<Real>::empty());
        done += some;
        requireFiniteAfter(stage, takenBefore + done, point, hand);
    }
}

/// @brief Advances `point`, in place, by `steps` steps of `sequence`, which end the first `taken` of the warm-up in single precision, and tells `progress`, if there is one, that the warm-up has taken `taken` steps.
void advanceAndTell(const CfdTimeSequence<float>& sequence, Vec<float> point, Handle& hand, size_t steps, size_t taken, const LyapunovProgress* progress) {
    advanceAndLook(sequence, point, hand, steps, "warm-up in single precision", taken - steps);
    if (progress) progress->warmedUp(taken);
}

/// @brief Advances `point`, in place, by the warm-up steps that `plan` takes in single precision, a stretch at a time, telling `progress` after each stretch if there is one.
void takeTheSinglePrecisionSteps(const CfdTimeSequence<float>& sequence, Vec<float> point, Handle& hand, const LyapunovPlan& plan, const LyapunovProgress* progress) {
    const size_t stretch = stretchOfTheSinglePrecisionWarmUp(plan, progress), all = plan.singlePrecisionWarmupSteps;
    for (size_t taken = 0; taken < all;) {
        const size_t steps = std::min(stretch, all - taken);
        taken += steps;
        advanceAndTell(sequence, point, hand, steps, taken, progress);
    }
}

} // namespace

template<typename Real>
std::vector<Real> startedUpFlow(const SimulationConfig& config) {
    if (!config.hasStartUp()) return {};
    const std::unique_ptr<CfdTimeSequence<Real>> sequence = sequenceOf<Real>(config.forTheStartUp());
    Handles hands(1, sequence->gpuIndex());
    const Vec<Real> point = startOf(*sequence, hands[0]);
    advanceAndLook(*sequence, point, hands[0], static_cast<size_t>(config.startUpSteps()), "start-up", 0);
    return point.toHost(hands[0]);
}

template std::vector<float> startedUpFlow<float>(const SimulationConfig&);
template std::vector<double> startedUpFlow<double>(const SimulationConfig&);

namespace {

/// @return The flow after the warm-up steps that `plan` takes in single precision, taken from `startedUp`, the flow after the start-up, if the start-up took steps, and otherwise from the starting flow of `single`.
std::vector<float> steppedInSinglePrecision(const SimulationConfig& single, const std::vector<float>& startedUp, const LyapunovPlan& plan, const LyapunovProgress* progress) {
    const std::unique_ptr<CfdTimeSequence<float>> sequence = sequenceOf<float>(single);
    Handles hands(1, sequence->gpuIndex());
    const Vec<float> point = startingPointAfter(*sequence, hands[0], startedUp);
    takeTheSinglePrecisionSteps(*sequence, point, hands[0], plan, progress);
    return point.toHost(hands[0]);
}

} // namespace

template<typename Real>
std::vector<Real> warmedUpInSinglePrecision(const SimulationConfig& config, const LyapunovPlan& plan, const LyapunovProgress* progress) {
    if (plan.singlePrecisionWarmupSteps == 0) return {};
    const SimulationConfig single = config.withPrecision(Precision::Single);
    const std::vector<float> flow = steppedInSinglePrecision(single, startedUpFlow<float>(single), plan, progress);
    return std::vector<Real>(flow.begin(), flow.end());
}

template std::vector<float> warmedUpInSinglePrecision<float>(const SimulationConfig&, const LyapunovPlan&, const LyapunovProgress*);
template std::vector<double> warmedUpInSinglePrecision<double>(const SimulationConfig&, const LyapunovPlan&, const LyapunovProgress*);

namespace {

/// @return The flow that the solver of the measurement starts from, if something has stepped it already: the flow after the start-up, and after the warm-up steps in single precision if the plan takes some. Nothing if no step has been taken.
template<typename Real>
std::vector<Real> flowBeforeTheMeasurement(const SimulationConfig& config, const LyapunovPlan& plan, const LyapunovProgress* progress) {
    if (plan.singlePrecisionWarmupSteps > 0) return warmedUpInSinglePrecision<Real>(config, plan, progress);
    return startedUpFlow<Real>(config);
}

/// @return The estimate of the exponents of `sequence` that `plan` asks for, per unit of time, largest first, told to `progress` if there is one; `timeStep` is the time that one step of the sequence takes, and `before` is the flow that the start-up and the warm-up in single precision left, if they took steps.
template<typename Real>
LyapunovEstimate<Real> estimateOf(CfdTimeSequence<Real>& sequence, const LyapunovPlan& plan, Real timeStep, const LyapunovProgress* progress, const std::vector<Real>& before) {
    Handles hands(plan.numExponents, sequence.gpuIndex());
    Mat<Real> buffer = Mat<Real>::create(sequence.stateSize(), LyapunovExponent<Real>::bufferColumns(sequence, plan.numExponents), hands[0]);
    Vec<Real> singletons = Vec<Real>::create(LyapunovExponent<Real>::numSingletons(plan.numExponents), hands[0]);
    const LyapunovExponent<Real> lyapunov(sequence, buffer, singletons, hands);
    return estimateFrom(lyapunov, startingPointAfter(sequence, hands[0], before), plan, timeStep, progress);
}

/// @return The result of a measurement that took the intervals of `estimate` of the flow of `stateSize` numbers that takes `timeStep` for a step, with the exponents and the Kaplan-Yorke dimension in doubles and what the estimate says of which exponents settled.
template<typename Real>
LyapunovResult resultOfTheEstimate(const LyapunovEstimate<Real>& estimate, size_t stateSize, const LyapunovPlan& plan, double timeStep) {
    const double timeMeasured = static_cast<double>(estimate.intervalsDone * plan.stepsPerInterval) * timeStep;
    return {stateSize, timeMeasured, std::vector<double>(estimate.exponents.begin(), estimate.exponents.end()), static_cast<double>(AttractorDim<Real>::kaplanYorke(estimate.exponents)),
            estimate.intervalsDone, estimate.spread, estimate.settled};
}

/// @return The measurement that `plan` asks for, in numbers of type `Real`, told to `progress` if there is one. The start-up and the warm-up steps in single precision come first, before the solver of the measurement is built.
template<typename Real>
LyapunovResult measureIn(const SimulationConfig& config, const LyapunovPlan& plan, const LyapunovProgress* progress) {
    const std::vector<Real> before = flowBeforeTheMeasurement<Real>(config, plan, progress);
    const std::unique_ptr<CfdTimeSequence<Real>> sequence = sequenceOf<Real>(config);
    const LyapunovEstimate<Real> estimate = estimateOf(*sequence, plan, static_cast<Real>(config.timeStep), progress, before);
    return resultOfTheEstimate(estimate, sequence->stateSize(), plan, config.timeStep);
}

/// @return The measurement that `plan` asks for, in the precision of `config`, told to `progress` if there is one.
LyapunovResult measureInThePrecisionOf(const SimulationConfig& config, const LyapunovPlan& plan, const LyapunovProgress* progress) {
    plan.requireUsable();
    return withPrecisionOf(config, [&](auto precision) { return measureIn<typename decltype(precision)::type>(config, plan, progress); });
}

/// @throws std::invalid_argument if `progress` cannot be told: it is told after no interval, or it has no function to tell the warm-up or the intervals to.
void requireTellable(const LyapunovProgress& progress) {
    if (progress.everyIntervals == 0) throw std::invalid_argument("a measurement that tells its progress must tell it at least every interval");
    if (!progress.warmedUp || !progress.measured) throw std::invalid_argument("a measurement that tells its progress needs a function for the warm-up and one for the intervals");
}

/// @return The times of the bare steps that the solver of `sequence` takes one after another from its starting flow, as a path of the measurement takes them, with the seconds since `settingUpBegan` as the time of setting up.
template<typename Real>
resource_estimate::SpeedMeasurement timeStepsOf(const CfdTimeSequence<Real>& sequence, const resource_estimate::SpeedPlan& plan, std::chrono::steady_clock::time_point settingUpBegan) {
    const double setupSeconds = resource_estimate::secondsSince(settingUpBegan);
    const auto step = [&] { sequence.takeStepInTheSolver(); };
    return resource_estimate::withSetupSeconds(resource_estimate::timeSteps(plan, resource_estimate::precisionOfNumbers<Real>(), step), setupSeconds);
}

/// @return The rehearsal of the measurement, in numbers of type `Real`, with the seconds that building the solver and starting the flow took.
template<typename Real>
resource_estimate::SpeedMeasurement rehearseAMeasurementIn(const SimulationConfig& config, const resource_estimate::SpeedPlan& plan) {
    const auto started = std::chrono::steady_clock::now();
    const std::unique_ptr<CfdTimeSequence<Real>> sequence = sequenceOf<Real>(config);
    sequence->startFlow();
    return timeStepsOf(*sequence, plan, started);
}

} // namespace

namespace {

/// @return The rehearsal of the warm-up steps that `config` takes in single precision, which is of the same measurement with its numbers in single precision; nothing if it takes none.
std::shared_ptr<const resource_estimate::SpeedMeasurement> rehearsalInSinglePrecision(const SimulationConfig& config, const resource_estimate::SpeedPlan& plan) {
    if (config.lyapunov.singlePrecisionWarmupSteps == 0) return nullptr;
    return std::make_shared<const resource_estimate::SpeedMeasurement>(rehearseAMeasurementIn<float>(config.withPrecision(Precision::Single), plan));
}

} // namespace

resource_estimate::SpeedMeasurement measureLyapunovSpeed(const SimulationConfig& config, const resource_estimate::SpeedPlan& plan) {
    resource_estimate::SpeedMeasurement measurement = withPrecisionOf(config, [&](auto precision) { return rehearseAMeasurementIn<typename decltype(precision)::type>(config, plan); });
    measurement.inSinglePrecision = rehearsalInSinglePrecision(config, plan);
    return measurement;
}

LyapunovResult measureLyapunov(const SimulationConfig& config, const LyapunovPlan& plan) { return measureInThePrecisionOf(config, plan, nullptr); }

LyapunovResult measureLyapunov(const SimulationConfig& config, const LyapunovPlan& plan, const LyapunovProgress& progress) {
    requireTellable(progress);
    return measureInThePrecisionOf(config, plan, &progress);
}
