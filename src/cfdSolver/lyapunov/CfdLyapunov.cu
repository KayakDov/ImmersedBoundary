/**
 * @file CfdLyapunov.cu
 * @ingroup cfd_solver
 * @brief Implementation of measureLyapunov().
 */

#include "CfdLyapunov.h"

#include <algorithm>
#include <chrono>
#include <memory>
#include <stdexcept>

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

/// @return What `progress` is to be told, as LyapunovExponent tells it, for exponents of type `Real`: the warm-up steps counted from `warmupStepsBefore`, which others took before, and the exponents and their dimension in doubles.
template<typename Real>
LyapunovObserver<Real> observerOf(const LyapunovProgress& progress, size_t warmupStepsBefore) {
    return {progress.everyIntervals, [&progress, warmupStepsBefore](size_t taken) { progress.warmedUp(warmupStepsBefore + taken); },
            [&progress](size_t intervalsDone, const std::vector<Real>& exponents) {
                progress.measured(intervalsDone, std::vector<double>(exponents.begin(), exponents.end()), static_cast<double>(AttractorDim<Real>::kaplanYorke(exponents)));
            }};
}

/// @return The exponents of the flow from `start`, which has taken the warm-up steps that `plan` takes in single precision, that `plan` asks for, per unit of time, largest first, told to `progress` if there is one; `timeStep` is the time that one step takes.
template<typename Real>
std::vector<Real> computeFrom(const LyapunovExponent<Real>& lyapunov, const Vec<Real>& start, const LyapunovPlan& plan, Real timeStep, const LyapunovProgress* progress) {
    const Real epsilon = static_cast<Real>(plan.epsilon);
    const size_t warmup = plan.warmupStepsInThePrecisionOfTheRun();
    if (!progress) return lyapunov.compute(start, plan.numIntervals, plan.stepsPerInterval, epsilon, timeStep, warmup, euclideanNorm<Real>());
    return lyapunov.compute(start, plan.numIntervals, plan.stepsPerInterval, epsilon, timeStep, warmup, euclideanNorm<Real>(), observerOf<Real>(*progress, plan.singlePrecisionWarmupSteps));
}

/// @return The steps that the warm-up in single precision takes between two tellings of `progress`: as many as `everyIntervals` intervals take, or all of them in one stretch if nothing is told.
size_t stretchOfTheSinglePrecisionWarmUp(const LyapunovPlan& plan, const LyapunovProgress* progress) {
    return progress ? progress->everyIntervals * plan.stepsPerInterval : plan.singlePrecisionWarmupSteps;
}

/// @brief Advances `point`, in place, by `steps` steps of `sequence`, and tells `progress`, if there is one, that the warm-up has taken `taken` steps.
void advanceAndTell(const CfdTimeSequence<float>& sequence, Vec<float> point, Handle& hand, size_t steps, size_t taken, const LyapunovProgress* progress) {
    sequence.advancePoint(point, steps, hand, Mat<float>::empty());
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
std::vector<Real> warmedUpInSinglePrecision(const SimulationConfig& config, const LyapunovPlan& plan, const LyapunovProgress* progress) {
    if (plan.singlePrecisionWarmupSteps == 0) return {};
    const std::unique_ptr<CfdTimeSequence<float>> sequence = sequenceOf<float>(config.withPrecision(Precision::Single));
    Handles hands(1, sequence->gpuIndex());
    const Vec<float> point = startOf(*sequence, hands[0]);
    takeTheSinglePrecisionSteps(*sequence, point, hands[0], plan, progress);
    const std::vector<float> flow = point.toHost(hands[0]);
    return std::vector<Real>(flow.begin(), flow.end());
}

template std::vector<float> warmedUpInSinglePrecision<float>(const SimulationConfig&, const LyapunovPlan&, const LyapunovProgress*);
template std::vector<double> warmedUpInSinglePrecision<double>(const SimulationConfig&, const LyapunovPlan&, const LyapunovProgress*);

namespace {

/// @return The point that the measurement starts from, in an array on `hand`'s GPU: the flow that `warmed` holds, if the warm-up took steps in single precision, and otherwise the starting point of `sequence`. The flow of `sequence` is started either way.
template<typename Real>
Vec<Real> startOfTheMeasurement(CfdTimeSequence<Real>& sequence, Handle& hand, const std::vector<Real>& warmed) {
    if (warmed.empty()) return startOf(sequence, hand);
    sequence.startFlow();
    return Vec<Real>::create(warmed, hand);
}

/// @return The exponents of `sequence` that `plan` asks for, per unit of time, largest first, told to `progress` if there is one; `timeStep` is the time that one step of the sequence takes, and `warmed` is the flow that the warm-up in single precision left, if it took steps.
template<typename Real>
std::vector<Real> exponentsOf(CfdTimeSequence<Real>& sequence, const LyapunovPlan& plan, Real timeStep, const LyapunovProgress* progress, const std::vector<Real>& warmed) {
    Handles hands(plan.numExponents, sequence.gpuIndex());
    Mat<Real> buffer = Mat<Real>::create(sequence.stateSize(), LyapunovExponent<Real>::bufferColumns(sequence, plan.numExponents), hands[0]);
    Vec<Real> singletons = Vec<Real>::create(LyapunovExponent<Real>::numSingletons(plan.numExponents), hands[0]);
    const LyapunovExponent<Real> lyapunov(sequence, buffer, singletons, hands);
    return computeFrom(lyapunov, startOfTheMeasurement(sequence, hands[0], warmed), plan, timeStep, progress);
}

/// @return The measurement that `plan` asks for, in numbers of type `Real`, told to `progress` if there is one. The warm-up steps in single precision come first, before the solver of the measurement is built.
template<typename Real>
LyapunovResult measureIn(const SimulationConfig& config, const LyapunovPlan& plan, const LyapunovProgress* progress) {
    const std::vector<Real> warmed = warmedUpInSinglePrecision<Real>(config, plan, progress);
    const std::unique_ptr<CfdTimeSequence<Real>> sequence = sequenceOf<Real>(config);
    const std::vector<Real> exponents = exponentsOf(*sequence, plan, static_cast<Real>(config.timeStep), progress, warmed);
    return {sequence->stateSize(), static_cast<double>(plan.numIntervals * plan.stepsPerInterval) * config.timeStep,
            std::vector<double>(exponents.begin(), exponents.end()), static_cast<double>(AttractorDim<Real>::kaplanYorke(exponents))};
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
