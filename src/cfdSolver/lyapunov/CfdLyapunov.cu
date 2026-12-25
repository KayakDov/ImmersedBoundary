/**
 * @file CfdLyapunov.cu
 * @ingroup cfd_solver
 * @brief Implementation of measureLyapunov().
 */

#include "CfdLyapunov.h"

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

/// @return What `progress` is to be told, as LyapunovExponent tells it, for exponents of type `Real`: the warm-up steps as they are, and the exponents and their dimension in doubles.
template<typename Real>
LyapunovObserver<Real> observerOf(const LyapunovProgress& progress) {
    return {progress.everyIntervals, progress.warmedUp, [&progress](size_t intervalsDone, const std::vector<Real>& exponents) {
                progress.measured(intervalsDone, std::vector<double>(exponents.begin(), exponents.end()), static_cast<double>(AttractorDim<Real>::kaplanYorke(exponents)));
            }};
}

/// @return The exponents of the flow from `start` that `plan` asks for, per unit of time, largest first, told to `progress` if there is one; `timeStep` is the time that one step takes.
template<typename Real>
std::vector<Real> computeFrom(const LyapunovExponent<Real>& lyapunov, const Vec<Real>& start, const LyapunovPlan& plan, Real timeStep, const LyapunovProgress* progress) {
    const Real epsilon = static_cast<Real>(plan.epsilon);
    if (!progress) return lyapunov.compute(start, plan.numIntervals, plan.stepsPerInterval, epsilon, timeStep, plan.warmupSteps, euclideanNorm<Real>());
    return lyapunov.compute(start, plan.numIntervals, plan.stepsPerInterval, epsilon, timeStep, plan.warmupSteps, euclideanNorm<Real>(), observerOf<Real>(*progress));
}

/// @return The exponents of `sequence` that `plan` asks for, per unit of time, largest first, told to `progress` if there is one; `timeStep` is the time that one step of the sequence takes.
template<typename Real>
std::vector<Real> exponentsOf(CfdTimeSequence<Real>& sequence, const LyapunovPlan& plan, Real timeStep, const LyapunovProgress* progress) {
    Handles hands(plan.numExponents, sequence.gpuIndex());
    Mat<Real> buffer = Mat<Real>::create(sequence.stateSize(), LyapunovExponent<Real>::bufferColumns(sequence, plan.numExponents), hands[0]);
    Vec<Real> singletons = Vec<Real>::create(LyapunovExponent<Real>::numSingletons(plan.numExponents), hands[0]);
    const LyapunovExponent<Real> lyapunov(sequence, buffer, singletons, hands);
    return computeFrom(lyapunov, startOf(sequence, hands[0]), plan, timeStep, progress);
}

/// @return The measurement that `plan` asks for, in numbers of type `Real`, told to `progress` if there is one.
template<typename Real>
LyapunovResult measureIn(const SimulationConfig& config, const LyapunovPlan& plan, const LyapunovProgress* progress) {
    const std::unique_ptr<CfdTimeSequence<Real>> sequence = sequenceOf<Real>(config);
    const std::vector<Real> exponents = exponentsOf(*sequence, plan, static_cast<Real>(config.timeStep), progress);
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

/// @return The times of the steps of one path through `sequence`, taken as the measurement takes them, from `point` on `hand`'s GPU, with the seconds since `settingUpBegan` as the time of setting up.
template<typename Real>
resource_estimate::SpeedMeasurement timeStepsOf(CfdTimeSequence<Real>& sequence, Vec<Real> point, Handle& hand, const resource_estimate::SpeedPlan& plan,
                                                std::chrono::steady_clock::time_point settingUpBegan) {
    const double setupSeconds = resource_estimate::secondsSince(settingUpBegan);
    const auto step = [&] { sequence.nextPoint(point, point, hand, Mat<Real>::empty()); };
    return resource_estimate::withSetupSeconds(resource_estimate::timeSteps(plan, resource_estimate::precisionOfNumbers<Real>(), step), setupSeconds);
}

/// @return The rehearsal of the measurement, in numbers of type `Real`, with the seconds that building the solver and starting the flow took.
template<typename Real>
resource_estimate::SpeedMeasurement rehearseAMeasurementIn(const SimulationConfig& config, const resource_estimate::SpeedPlan& plan) {
    const auto started = std::chrono::steady_clock::now();
    const std::unique_ptr<CfdTimeSequence<Real>> sequence = sequenceOf<Real>(config);
    Handles hands(1, sequence->gpuIndex());
    return timeStepsOf(*sequence, startOf(*sequence, hands[0]), hands[0], plan, started);
}

} // namespace

resource_estimate::SpeedMeasurement measureLyapunovSpeed(const SimulationConfig& config, const resource_estimate::SpeedPlan& plan) {
    return withPrecisionOf(config, [&](auto precision) { return rehearseAMeasurementIn<typename decltype(precision)::type>(config, plan); });
}

LyapunovResult measureLyapunov(const SimulationConfig& config, const LyapunovPlan& plan) { return measureInThePrecisionOf(config, plan, nullptr); }

LyapunovResult measureLyapunov(const SimulationConfig& config, const LyapunovPlan& plan, const LyapunovProgress& progress) {
    requireTellable(progress);
    return measureInThePrecisionOf(config, plan, &progress);
}
