/**
 * @file LyapunovExponentTest.cu
 * @brief Tests for LyapunovExponent (src/ODE/LyapunovExponent.h): the Lorenz system's largest and top three exponents, under the Euclidean
 * norm and under pseudo-norms, on one handle and on several. Suite: ODELyapunov.
 *
 * The convergence studies in this file are disabled, so that running every test stays quick and quiet. Run one on demand with
 *   --gtest_also_run_disabled_tests --gtest_filter=ODELyapunov.DISABLED_ConvergenceStudy
 */

#include "ODE/Lorenz.cuh"
#include "ODE/LyapunovExponent.h"
#include "ODE/TimeSequence.h"
#include "deviceArrays/headers/Handles.h"
#include "deviceArrays/headers/Mat.h"
#include "deviceArrays/headers/Singleton.h"
#include "deviceArrays/headers/Vec.h"
#include "deviceArrays/headers/handle.h"
#include "math/Real3d.h"
#include "common/ThrownErrors.h"

#include <gtest/gtest.h>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

/**
 * @brief Lorenz's system, which says how its paths were advanced: it counts the calls of advanceTogether() and keeps what the last was given, and then advances the
 *        paths as a sequence does by default.
 */
class WatchedLorenz final : public TimeSequence<double> {
public:
    /// @param stepSize RK4 timestep.
    /// @param handle Used only during construction.
    WatchedLorenz(double stepSize, Handle& handle) : lorenz_(stepSize, handle) {}

    /// @return The scratch columns that Lorenz needs.
    size_t scratchColumns() const override { return lorenz_.scratchColumns(); }

    /// @brief Advances one path by Lorenz's step.
    void nextPoint(const Vec<double>& currentPoint, Vec<double> nextPoint, Handle& hand, Mat<double> scratch) const override {
        lorenz_.nextPoint(currentPoint, nextPoint, hand, scratch);
    }

    /// @brief Counts the call and keeps its arguments, then advances the paths as a sequence does by default.
    void advanceTogether(std::vector<Iterator>& paths, size_t steps) const override {
        ++calls;
        pathsGiven = paths.size();
        stepsGiven = steps;
        TimeSequence<double>::advanceTogether(paths, steps);
    }

    mutable size_t calls = 0;      ///< How many times advanceTogether() was called.
    mutable size_t pathsGiven = 0; ///< How many paths the last call was given.
    mutable size_t stepsGiven = 0; ///< How many steps the last call was given.

private:
    Lorenz<double> lorenz_;
};

/// @return The two exponents of Lorenz's system that `sequence` gives over `intervals` intervals of `steps` steps from (1, 1, 1), on two handles.
std::vector<double> twoExponentsOf(TimeSequence<double>& sequence, Handles& handles, size_t intervals, size_t steps) {
    Handle& handle = handles[0];
    auto buffer = Mat<double>::create(3, LyapunovExponent<double>::bufferColumns(sequence, 2), handle);
    auto singletons = Vec<double>::create(LyapunovExponent<double>::numSingletons(2), handle);
    LyapunovExponent<double> lyapunov(sequence, buffer, singletons, handles);
    return lyapunov.compute(Vec<double>::create(std::vector<double>{1.0, 1.0, 1.0}, handle), intervals, steps, 1e-8, 0.005, 0, euclideanNorm<double>());
}

/**
 * @brief A system of two numbers: every step halves the first and leaves the second as it is, so that the second is only a free constant, which projection() removes from every
 *        deviation. It steps in place only.
 * @tparam Real Type of the numbers.
 */
template<typename Real>
class HalvingWithAFreeConstant final : public TimeSequence<Real> {
public:
    /// @param handle Used only during construction.
    explicit HalvingWithAFreeConstant(Handle& handle) : minusHalf_(Singleton<Real>::create(handle)) {
        minusHalf_.set(static_cast<Real>(-0.5), handle);
        handle.synch();
    }

    /// @brief Halves the first number of the point, which is both the current point and the next.
    void nextPoint(const Vec<Real>& currentPoint, Vec<Real> nextPoint, Handle& hand, Mat<Real>) const override {
        nextPoint.subVec(0, 1).add(currentPoint.subVec(0, 1), &minusHalf_, &hand);
    }

protected:
    /// @brief Sets the second number of the deviation to zero.
    void projection(Vec<Real>& deviation, Handle& hand) const override { deviation.subVec(1, 1).fill(static_cast<Real>(0), hand); }

private:
    Singleton<Real> minusHalf_;
};

}  // namespace

/// @return The top three exponents of Lorenz's system, in numbers of type `Real`, over 2500 intervals of 20 steps of 0.005 from (1, 1, 1), with one handle for each and deviations of length `epsilon`.
template<typename Real>
std::vector<Real> topThreeExponentsOfLorenz(Real epsilon) {
    constexpr size_t N = 3, numExponents = 3;
    Handles hands(numExponents);
    Lorenz<Real> equation(static_cast<Real>(0.005), hands[0]);
    auto lyapunovBuffer = Mat<Real>::create(N, LyapunovExponent<Real>::bufferColumns(equation, numExponents), hands[0]);
    auto lyapunovSingletons = Vec<Real>::create(LyapunovExponent<Real>::numSingletons(numExponents), hands[0]);
    LyapunovExponent<Real> lyapunov(equation, lyapunovBuffer, lyapunovSingletons, hands);
    auto initialPoint = Vec<Real>::create(std::vector<Real>{1, 1, 1}, hands[0]);
    return lyapunov.compute(initialPoint, 2500, 20, epsilon, static_cast<Real>(0.005), 0, euclideanNorm<Real>());
}

/// Expects `exponents` to be the top three of Lorenz's system: the largest near 0.9056 and the middle one near zero, each to `tolerance`, their sum near the trace of the Jacobian, to `traceTolerance`, and all three in descending order.
template<typename Real>
void expectTheTopThreeExponentsOfLorenz(const std::vector<Real>& exponents, double tolerance, double traceTolerance) {
    constexpr double expectedLargest = 0.9056;
    constexpr double expectedTrace = -(10.0 + 1.0 + 8.0 / 3.0);
    ASSERT_EQ(exponents.size(), 3u);
    EXPECT_NEAR(exponents[0], expectedLargest, tolerance);
    EXPECT_NEAR(exponents[1], 0.0, tolerance);
    EXPECT_NEAR(exponents[0] + exponents[1] + exponents[2], expectedTrace, traceTolerance);
    EXPECT_GT(exponents[0], exponents[1]);
    EXPECT_GT(exponents[1], exponents[2]);
}

/// @return The one exponent of the two numbers (1, 5) that `sequence` gives over 20 intervals of 10 steps of `timeStep`, on the handle of `handles`, with deviations of length 1e-3.
template<typename Real>
Real oneExponentOf(TimeSequence<Real>& sequence, Handles& handles, Real timeStep) {
    Handle& hand = handles[0];
    auto buffer = Mat<Real>::create(2, LyapunovExponent<Real>::bufferColumns(sequence, 1), hand);
    auto singletons = Vec<Real>::create(LyapunovExponent<Real>::numSingletons(1), hand);
    LyapunovExponent<Real> lyapunov(sequence, buffer, singletons, handles);
    return lyapunov.compute(Vec<Real>::create(std::vector<Real>{1, 5}, hand), 20, 10, static_cast<Real>(1e-3), timeStep, 0, euclideanNorm<Real>()).at(0);
}

/**
 * @brief Verifies that a direction which the sequence's projection() removes is not in the exponent: the first number of the system above is halved by every step, which is
 *        an exponent of ln(1/2) over the step size, and the second never changes, which would be an exponent of zero that the largest exponent would be, were it a deviation.
 */
TEST(ODELyapunov, AFreeConstantThatTheProjectionRemovesIsNotAnExponent) {
    Handles handles(1);
    HalvingWithAFreeConstant<double> halving(handles[0]);
    EXPECT_NEAR(oneExponentOf<double>(halving, handles, 0.005), std::log(0.5) / 0.005, 1e-6);
}

/**
 * @brief Verifies the same in single precision, with steps of 0.05, so that the product of the growth that a run keeps, e to the exponent, is far from the smallest number of single
 *        precision: with steps of 0.005 it would be 1e-60 and a measurement would find its exponent infinite.
 */
TEST(ODELyapunovSinglePrecision, AFreeConstantThatTheProjectionRemovesIsNotAnExponent) {
    Handles handles(1);
    HalvingWithAFreeConstant<float> halving(handles[0]);
    EXPECT_NEAR(oneExponentOf<float>(halving, handles, 0.05f), std::log(0.5) / 0.05, 0.05);
}

/**
 * @brief Verifies that every interval hands the reference path and every deviated path to the sequence's advanceTogether() in one call, with the steps of the
 *        interval, and that a sequence which only counts the calls gives the exponents that the sequence alone gives.
 */
TEST(ODELyapunov, EveryIntervalAdvancesAllItsPathsThroughOneCallOfAdvanceTogether) {
    constexpr size_t intervals = 40, steps = 20;
    Handles handles(2);
    Lorenz<double> plain(0.005, handles[0]);
    WatchedLorenz watched(0.005, handles[0]);

    const std::vector<double> expected = twoExponentsOf(plain, handles, intervals, steps);
    const std::vector<double> found = twoExponentsOf(watched, handles, intervals, steps);

    EXPECT_EQ(watched.calls, intervals);
    EXPECT_EQ(watched.pathsGiven, 3u);
    EXPECT_EQ(watched.stepsGiven, steps);
    ASSERT_EQ(found.size(), expected.size());
    for (size_t index = 0; index < found.size(); ++index) EXPECT_DOUBLE_EQ(found[index], expected[index]);
}

constexpr double kUsualStepSize = 0.005;  ///< The RK4 step of Lorenz's system that the tests of the observer use, with which its paths stay on the attractor.
constexpr double kStepThatBlowsUp = 10.0; ///< An RK4 step far too large for Lorenz's system: its paths leave to infinity within a few dozen steps.

/// @brief What an observer was told: the warm-up steps taken after each stretch, and the intervals done with the exponents they gave.
struct WhatWasTold {
    std::vector<size_t> warmUps;                    ///< The steps of the warm-up taken, each time that the warm-up was told.
    std::vector<size_t> intervalsDone;              ///< The intervals done, each time that the exponents were told.
    std::vector<std::vector<double>> exponents;     ///< The exponents told each time, in the order of the tellings.
};

/// @return An observer that tells every `every` intervals and keeps in `told` what it is told.
LyapunovObserver<double> observerKeepingIn(WhatWasTold& told, size_t every) {
    return {every, [&told](size_t taken) { told.warmUps.push_back(taken); },
            [&told](size_t done, const std::vector<double>& exponents) { told.intervalsDone.push_back(done); told.exponents.push_back(exponents); }};
}

/// @return The two exponents of Lorenz's system that `lyapunov` gives over `intervals` intervals of `steps` steps after `warmup` steps, from (1, 1, 1), told to `observer` if there is one.
std::vector<double> twoExponentsAfterAWarmUp(LyapunovExponent<double>& lyapunov, Handle& handle, size_t intervals, size_t steps, size_t warmup, const LyapunovObserver<double>* observer) {
    const auto start = Vec<double>::create(std::vector<double>{1.0, 1.0, 1.0}, handle);
    if (!observer) return lyapunov.compute(start, intervals, steps, 1e-8, 0.005, warmup, euclideanNorm<double>());
    return lyapunov.compute(start, intervals, steps, 1e-8, 0.005, warmup, euclideanNorm<double>(), *observer);
}

/// @brief What the tests of the observer share: Lorenz's system and the LyapunovExponent of its two exponents on two handles.
struct ObservedLorenz {
    /// @param stepSize The time step of the system's RK4 steps.
    explicit ObservedLorenz(double stepSize)
        : handles(2), equation(stepSize, handles[0]), buffer(Mat<double>::create(3, LyapunovExponent<double>::bufferColumns(equation, 2), handles[0])),
          singletons(Vec<double>::create(LyapunovExponent<double>::numSingletons(2), handles[0])), lyapunov(equation, buffer, singletons, handles) {}

    Handles handles;                  ///< Two handles, one for each exponent.
    Lorenz<double> equation;          ///< The system.
    Mat<double> buffer;               ///< The workspace of the exponents.
    Vec<double> singletons;           ///< The scalars of the exponents.
    LyapunovExponent<double> lyapunov; ///< What the tests ask.
};

/**
 * @brief Verifies that an observer is told the warm-up in stretches of as many steps as `every` intervals take, with the last stretch the remainder, and told the intervals after every
 *        `every` of them, and that the exponents of the last telling are those that compute() returns when the last interval is one that is told.
 */
TEST(ODELyapunov, AnObserverIsToldTheWarmUpInStretchesAndTheIntervalsAtTheStepsItAsksFor) {
    constexpr size_t intervals = 40, steps = 20, every = 8, warmup = 250;
    ObservedLorenz lorenz(kUsualStepSize);
    WhatWasTold told;
    const LyapunovObserver<double> observer = observerKeepingIn(told, every);

    const std::vector<double> found = twoExponentsAfterAWarmUp(lorenz.lyapunov, lorenz.handles[0], intervals, steps, warmup, &observer);

    EXPECT_EQ(told.warmUps, (std::vector<size_t>{every * steps, warmup}));
    EXPECT_EQ(told.intervalsDone, (std::vector<size_t>{8, 16, 24, 32, 40}));
    ASSERT_EQ(told.exponents.back().size(), found.size());
    for (size_t index = 0; index < found.size(); ++index) EXPECT_DOUBLE_EQ(told.exponents.back()[index], found[index]);
}

/**
 * @brief Verifies that telling changes no exponent: a measurement that is told how it goes returns what the same measurement returns without an observer.
 */
TEST(ODELyapunov, TellingAnObserverChangesNoExponent) {
    constexpr size_t intervals = 30, steps = 20, warmup = 100;
    ObservedLorenz lorenz(kUsualStepSize);
    WhatWasTold told;
    const LyapunovObserver<double> observer = observerKeepingIn(told, 7);

    const std::vector<double> silent = twoExponentsAfterAWarmUp(lorenz.lyapunov, lorenz.handles[0], intervals, steps, warmup, nullptr);
    const std::vector<double> observed = twoExponentsAfterAWarmUp(lorenz.lyapunov, lorenz.handles[0], intervals, steps, warmup, &observer);

    ASSERT_EQ(observed.size(), silent.size());
    for (size_t index = 0; index < silent.size(); ++index) EXPECT_DOUBLE_EQ(observed[index], silent[index]);
}

/**
 * @brief Verifies that the exponents told after k intervals of a longer measurement are those of a measurement that is k intervals long, from the same start and warm-up: the running
 *        products of the longer one hold their growth to the power 1/T of the whole, and the telling undoes that.
 */
TEST(ODELyapunov, TheExponentsToldAfterSomeIntervalsAreThoseOfAMeasurementThatLong) {
    constexpr size_t intervals = 40, steps = 20, every = 10, warmup = 100;
    ObservedLorenz lorenz(kUsualStepSize);
    WhatWasTold told;
    const LyapunovObserver<double> observer = observerKeepingIn(told, every);
    twoExponentsAfterAWarmUp(lorenz.lyapunov, lorenz.handles[0], intervals, steps, warmup, &observer);
    ASSERT_EQ(told.intervalsDone.size(), intervals / every);

    for (size_t telling = 0; telling < told.intervalsDone.size(); ++telling) {
        SCOPED_TRACE("after " + std::to_string(told.intervalsDone[telling]) + " intervals");
        const std::vector<double> shorter = twoExponentsAfterAWarmUp(lorenz.lyapunov, lorenz.handles[0], told.intervalsDone[telling], steps, warmup, nullptr);
        for (size_t index = 0; index < shorter.size(); ++index) EXPECT_NEAR(told.exponents[telling][index], shorter[index], 1e-9 * (1.0 + std::abs(shorter[index])));
    }
}

/// @brief Verifies that an observer that is to be told every zero intervals is refused, and a measurement of no interval is refused with an observer too.
TEST(ODELyapunov, AnObserverToldEveryZeroIntervalsIsRefused) {
    ObservedLorenz lorenz(kUsualStepSize);
    WhatWasTold told;
    const LyapunovObserver<double> never = observerKeepingIn(told, 0);
    const LyapunovObserver<double> fine = observerKeepingIn(told, 1);

    EXPECT_THROW(twoExponentsAfterAWarmUp(lorenz.lyapunov, lorenz.handles[0], 10, 5, 0, &never), std::invalid_argument);
    EXPECT_THROW(twoExponentsAfterAWarmUp(lorenz.lyapunov, lorenz.handles[0], 0, 5, 0, &fine), std::invalid_argument);
    EXPECT_TRUE(told.intervalsDone.empty());
}

/// @return What `lyapunov` finds of Lorenz's two exponents over at most `intervals` intervals of `steps` steps after `warmup` steps, from (1, 1, 1), under `rule` and told to `observer`, where there are any.
LyapunovEstimate<double> twoExponentsUnderARule(LyapunovExponent<double>& lyapunov, Handle& handle, size_t intervals, size_t steps, size_t warmup, const SettlingRule* rule,
                                                const LyapunovObserver<double>* observer) {
    const auto start = Vec<double>::create(std::vector<double>{1.0, 1.0, 1.0}, handle);
    return lyapunov.measure(start, intervals, steps, 1e-8, 0.005, warmup, euclideanNorm<double>(), observer, rule);
}

/// @brief Verifies that a measurement given no rule takes every interval, says nothing of settling, and finds what compute() finds.
TEST(ODELyapunov, AMeasurementWithoutARuleTakesEveryIntervalAndSaysNothingOfSettling) {
    constexpr size_t intervals = 30, steps = 20, warmup = 100;
    ObservedLorenz lorenz(kUsualStepSize);
    const LyapunovEstimate<double> estimate = twoExponentsUnderARule(lorenz.lyapunov, lorenz.handles[0], intervals, steps, warmup, nullptr, nullptr);
    const std::vector<double> computed = twoExponentsAfterAWarmUp(lorenz.lyapunov, lorenz.handles[0], intervals, steps, warmup, nullptr);
    EXPECT_EQ(estimate.intervalsDone, intervals);
    EXPECT_TRUE(estimate.spread.empty());
    EXPECT_TRUE(estimate.settled.empty());
    EXPECT_FALSE(estimate.allSettled());
    ASSERT_EQ(estimate.exponents.size(), computed.size());
    for (size_t index = 0; index < computed.size(); ++index) EXPECT_DOUBLE_EQ(estimate.exponents[index], computed[index]);
}

/**
 * @brief Verifies that a rule whose tolerance is met at the first look at which every estimate that it compares is there ends the measurement at that look: with estimates kept every 5
 *        intervals and 3 compared, that is after 15 intervals, and every exponent is settled.
 */
TEST(ODELyapunov, ARuleThatFindsTheEstimatesSettledEndsTheMeasurementAtTheFirstLookThatDoes) {
    constexpr size_t intervals = 40, steps = 20, warmup = 100;
    ObservedLorenz lorenz(kUsualStepSize);
    const SettlingRule rule{5, 3, 1e9};
    const LyapunovEstimate<double> estimate = twoExponentsUnderARule(lorenz.lyapunov, lorenz.handles[0], intervals, steps, warmup, &rule, nullptr);
    EXPECT_EQ(estimate.intervalsDone, 15u);
    EXPECT_TRUE(estimate.allSettled());
    EXPECT_EQ(estimate.settled, (std::vector<bool>{true, true}));
    ASSERT_EQ(estimate.spread.size(), 2u);
    for (const double spread : estimate.spread) EXPECT_TRUE(std::isfinite(spread) && spread >= 0.0);
}

/// @brief Verifies that the exponents of a measurement that ended early are those of a measurement that is that many intervals long, from the same start and warm-up.
TEST(ODELyapunov, TheExponentsOfAMeasurementThatEndedEarlyAreThoseOfAMeasurementThatLong) {
    constexpr size_t intervals = 40, steps = 20, warmup = 100;
    ObservedLorenz lorenz(kUsualStepSize);
    const SettlingRule rule{5, 3, 1e9};
    const LyapunovEstimate<double> early = twoExponentsUnderARule(lorenz.lyapunov, lorenz.handles[0], intervals, steps, warmup, &rule, nullptr);
    const std::vector<double> shorter = twoExponentsAfterAWarmUp(lorenz.lyapunov, lorenz.handles[0], early.intervalsDone, steps, warmup, nullptr);
    ASSERT_EQ(early.exponents.size(), shorter.size());
    for (size_t index = 0; index < shorter.size(); ++index) EXPECT_NEAR(early.exponents[index], shorter[index], 1e-9 * (1.0 + std::abs(shorter[index])));
}

/**
 * @brief Verifies that a rule whose tolerance is never met takes every interval, finds what compute() finds, and says that no exponent settled and by how much the latest estimates
 *        differ: looking at the estimates changes none of them.
 */
TEST(ODELyapunov, ARuleWhoseToleranceIsNeverMetTakesEveryIntervalAndSaysThatNoExponentSettled) {
    constexpr size_t intervals = 40, steps = 20, warmup = 100;
    ObservedLorenz lorenz(kUsualStepSize);
    const SettlingRule rule{5, 3, 1e-12};
    const LyapunovEstimate<double> estimate = twoExponentsUnderARule(lorenz.lyapunov, lorenz.handles[0], intervals, steps, warmup, &rule, nullptr);
    const std::vector<double> computed = twoExponentsAfterAWarmUp(lorenz.lyapunov, lorenz.handles[0], intervals, steps, warmup, nullptr);
    EXPECT_EQ(estimate.intervalsDone, intervals);
    EXPECT_FALSE(estimate.allSettled());
    EXPECT_EQ(estimate.settled, (std::vector<bool>{false, false}));
    ASSERT_EQ(estimate.spread.size(), 2u);
    for (const double spread : estimate.spread) EXPECT_GT(spread, 1e-12);
    ASSERT_EQ(estimate.exponents.size(), computed.size());
    for (size_t index = 0; index < computed.size(); ++index) EXPECT_DOUBLE_EQ(estimate.exponents[index], computed[index]);
}

/// @brief Verifies that a rule that can never end the measurement, because it needs more intervals than there are, or cannot be used at all, is refused before the warm-up takes a step.
TEST(ODELyapunov, ARuleThatCannotSettleInTheIntervalsAskedForIsRefusedBeforeTheWarmUpBegins) {
    ObservedLorenz lorenz(kUsualStepSize);
    WhatWasTold told;
    const LyapunovObserver<double> observer = observerKeepingIn(told, 5);
    const SettlingRule tooLong{10, 5, 1e-3}, noSpacing{0, 5, 1e-3}, noTolerance{5, 3, 0.0};
    EXPECT_THROW(twoExponentsUnderARule(lorenz.lyapunov, lorenz.handles[0], 40, 20, 250, &tooLong, &observer), std::invalid_argument);
    EXPECT_THROW(twoExponentsUnderARule(lorenz.lyapunov, lorenz.handles[0], 40, 20, 250, &noSpacing, &observer), std::invalid_argument);
    EXPECT_THROW(twoExponentsUnderARule(lorenz.lyapunov, lorenz.handles[0], 40, 20, 250, &noTolerance, &observer), std::invalid_argument);
    EXPECT_TRUE(told.warmUps.empty());
}

/// @brief Verifies that a rule that needs exactly as many intervals as there are is allowed, and that an observer is told only until the measurement ends.
TEST(ODELyapunov, AnObserverIsToldOnlyUntilTheMeasurementEndsEarlyAndARuleThatNeedsEveryIntervalIsAllowed) {
    constexpr size_t steps = 20, warmup = 100;
    ObservedLorenz lorenz(kUsualStepSize);
    WhatWasTold told;
    const LyapunovObserver<double> observer = observerKeepingIn(told, 5);
    const SettlingRule rule{5, 3, 1e9};
    const LyapunovEstimate<double> early = twoExponentsUnderARule(lorenz.lyapunov, lorenz.handles[0], 40, steps, warmup, &rule, &observer);
    EXPECT_EQ(told.intervalsDone, (std::vector<size_t>{5, 10, 15}));
    EXPECT_EQ(early.intervalsDone, 15u);
    EXPECT_EQ(twoExponentsUnderARule(lorenz.lyapunov, lorenz.handles[0], 15, steps, warmup, &rule, nullptr).intervalsDone, 15u);
}

/**
 * @brief Verifies that a warm-up in which the reference path blows up stops the measurement, and says after how many steps of the warm-up it found the path not finite: a step far too
 *        large for the system sends its paths to infinity, and no exponent can be measured from there.
 */
TEST(ODELyapunov, AWarmUpInWhichThePathBlowsUpStopsTheMeasurementAndSaysHowManyStepsItTook) {
    ObservedLorenz lorenz(kStepThatBlowsUp);
    const std::string said = test_errors::runtimeErrorOf([&] { twoExponentsAfterAWarmUp(lorenz.lyapunov, lorenz.handles[0], 5, 5, 200, nullptr); });
    EXPECT_NE(said.find("The reference path is not finite after 200 steps of the warm-up"), std::string::npos) << said;
}

/// @brief Verifies that a long warm-up is looked at after every stretch of at most kMostWarmUpStepsBetweenLooks steps, so that a path that blew up long before the end of it is found there.
TEST(ODELyapunov, ALongWarmUpInWhichThePathBlowsUpIsFoundNotFiniteAfterTheFirstStretchOfLooks) {
    ObservedLorenz lorenz(kStepThatBlowsUp);
    const size_t warmUp = 3 * kMostWarmUpStepsBetweenLooks;
    const std::string said = test_errors::runtimeErrorOf([&] { twoExponentsAfterAWarmUp(lorenz.lyapunov, lorenz.handles[0], 5, 5, warmUp, nullptr); });
    const std::string expected = "after " + std::to_string(kMostWarmUpStepsBetweenLooks) + " steps of the warm-up";
    EXPECT_NE(said.find(expected), std::string::npos) << said;
}

/// @brief Verifies that an observer is told a warm-up in stretches as before, and a warm-up that finds the path finite is not stopped, when the stretches are longer than the looks.
TEST(ODELyapunov, AWarmUpInStretchesLongerThanTheLooksIsToldAndNotStoppedWhileThePathIsFinite) {
    constexpr size_t steps = kMostWarmUpStepsBetweenLooks + 5, every = 1;
    ObservedLorenz lorenz(kUsualStepSize);
    WhatWasTold told;
    const LyapunovObserver<double> observer = observerKeepingIn(told, every);
    const std::vector<double> found = twoExponentsAfterAWarmUp(lorenz.lyapunov, lorenz.handles[0], 1, steps, steps, &observer);
    EXPECT_EQ(told.warmUps, (std::vector<size_t>{steps}));
    for (const double exponent : found) EXPECT_TRUE(std::isfinite(exponent));
}

/**
 * @brief Verifies that LyapunovExponent computes the maximal exponent for
 *        the Lorenz system, on a single handle, under two norms.
 *
 * Runs trajectory integration across multiple renormalization intervals
 * and compares the resulting rate against the known chaotic attractor
 * value of approximately 0.9056, once with the Euclidean norm and once
 * measuring growth by the x component of each deviation alone, with
 * Gram-Schmidt and the reset still Euclidean. Both are held to the same
 * tolerance: the single-component norm is expected to converge just as
 * well, and this is where that gets checked.
 */
TEST(ODELyapunov, ComputesLorenzLargestExponent) {
    constexpr double stepSize = 0.005;
    constexpr size_t N = 3;
    constexpr size_t numExponents = 1;

    Handles handles(1);
    Handle& handle = handles[0];
    Lorenz<double> equation(stepSize, handle);

    auto lyapunovBuffer = Mat<double>::create(N, LyapunovExponent<double>::bufferColumns(equation, numExponents), handle);
    auto lyapunovSingletons = Vec<double>::create(LyapunovExponent<double>::numSingletons(numExponents), handle);
    LyapunovExponent<double> lyapunov(equation, lyapunovBuffer, lyapunovSingletons, handles);

    auto initialPoint = Vec<double>::create(std::vector<double>{1.0, 1.0, 1.0}, handle);

    constexpr size_t numIntervals = 2500;
    constexpr size_t stepsPerInterval = 20;
    constexpr double epsilon = 1e-8;
    constexpr double expectedLambda = 0.9056;
    constexpr double tolerance = 0.08;

    const Norm1d<double> xComponent(0);
    const Norm<double>* norms[] = {&euclideanNorm<double>(), &xComponent};

    for (size_t normIndex = 0; normIndex < std::size(norms); ++normIndex) {
        SCOPED_TRACE(normIndex == 0 ? "Euclidean norm" : "x component only");

        std::vector<double> exponents = lyapunov.compute(
            initialPoint,
            numIntervals,
            stepsPerInterval,
            epsilon,
            stepSize,
            0,
            *norms[normIndex]
        );

        EXPECT_NEAR(exponents[0], expectedLambda, tolerance);
    }
}

/**
 * @brief Verifies the top three Lyapunov exponents of the Lorenz system,
 *        one handle per exponent.
 *
 * Checks that the largest is near 0.9056 and the middle one near zero
 * (the direction along the flow), that the three come back in descending
 * order, and that they sum to the trace of the Jacobian. Lorenz's
 * divergence is the constant -(sigma + 1 + beta) = -41/3, so volume
 * contraction is deterministic: the sum converges far faster than any
 * single exponent does, which makes it the tightest check on the
 * orthonormalization -- the third exponent, near -14.57, is covered by
 * it rather than by a tolerance of its own. Expected values from
 * Hartl's "Lyapunov exponents in constrained and unconstrained ordinary
 * differential equations," Eq. 2.35 and 2.40.
 *
 * The deviations share columns with the scratch of handles that are
 * still stepping, so a missing join between streams would show up here
 * as garbage in the sum.
 *
 * The tolerances are 0.08 for the individual exponents and 0.01 for the sum.
 */
TEST(ODELyapunov, ComputesLorenzTopThreeExponents) {
    expectTheTopThreeExponentsOfLorenz(topThreeExponentsOfLorenz<double>(1e-8), 0.08, 0.01);
}

/**
 * @brief Verifies the same in single precision, which no measurement had been run in: deviations of length 1e-2, which single precision can tell from the point they start at, and
 *        tolerances of 0.15 for the individual exponents and 0.1 for the sum, because single precision's rounding sends a path elsewhere on the attractor than double precision's.
 */
TEST(ODELyapunovSinglePrecision, ComputesLorenzTopThreeExponents) {
    expectTheTopThreeExponentsOfLorenz(topThreeExponentsOfLorenz<float>(1e-2f), 0.15, 0.1);
}

/**
 * @brief Verifies the top three Lorenz exponents when growth is measured
 *        under a pseudo-norm, on three handles.
 *
 * Runs with the x component alone and with the x and y rows together.
 * Gram-Schmidt and the reset stay Euclidean; only the measurement of
 * growth changes, and it divides by the start length each perturbation
 * had under the pseudo-norm rather than by epsilon. Over a run that
 * differs from the Euclidean result only by end terms of the form
 * ln N(q) / T, so the individual exponents keep the usual 0.08 and the
 * trace check loosens from 0.01 to 0.05. A numpy model of the same
 * scheme on the same system landed within about 0.01 of the Euclidean
 * result and within 0.01 of the trace.
 */
TEST(ODELyapunov, ComputesLorenzTopThreeExponentsUnderPseudoNorms) {
    constexpr double stepSize = 0.005;
    constexpr size_t N = 3;
    constexpr size_t numExponents = 3;

    Handles hands(numExponents);
    Lorenz<double> equation(stepSize, hands[0]);

    auto lyapunovBuffer = Mat<double>::create(N, LyapunovExponent<double>::bufferColumns(equation, numExponents), hands[0]);
    auto lyapunovSingletons = Vec<double>::create(LyapunovExponent<double>::numSingletons(numExponents), hands[0]);
    LyapunovExponent<double> lyapunov(equation, lyapunovBuffer, lyapunovSingletons, hands);

    auto initialPoint = Vec<double>::create(std::vector<double>{1.0, 1.0, 1.0}, hands[0]);

    constexpr size_t numIntervals = 2500;
    constexpr size_t stepsPerInterval = 20;
    constexpr double epsilon = 1e-8;
    constexpr double expectedLargest = 0.9056;
    constexpr double expectedTrace = -(10.0 + 1.0 + 8.0 / 3.0);
    constexpr double tolerance = 0.08;
    constexpr double traceTolerance = 0.05;

    const Norm1d<double> xComponent(0);
    const NormRows<double> xyRows(0, 2);
    const Norm<double>* norms[] = {&xComponent, &xyRows};

    for (size_t normIndex = 0; normIndex < std::size(norms); ++normIndex) {
        SCOPED_TRACE(normIndex == 0 ? "x component only" : "x and y rows");

        std::vector<double> exponents = lyapunov.compute(
            initialPoint,
            numIntervals,
            stepsPerInterval,
            epsilon,
            stepSize,
            0,
            *norms[normIndex]
        );

        EXPECT_NEAR(exponents[0], expectedLargest, tolerance);
        EXPECT_NEAR(exponents[1], 0.0, tolerance);
        EXPECT_NEAR(exponents[0] + exponents[1] + exponents[2], expectedTrace, traceTolerance);
        EXPECT_GT(exponents[0], exponents[1]);
        EXPECT_GT(exponents[1], exponents[2]);
    }
}

namespace {

/**
 * @brief Runs one largest-Lyapunov-exponent estimate using an
 *        already-constructed LyapunovExponent computing a single
 *        exponent.
 *
 * Does not build a new Lorenz or LyapunovExponent itself; only start,
 * numIntervals, stepsPerInterval, and warmupSteps vary per call.
 * stepSize is still taken as a parameter, purely for compute()'s dt
 * argument, and must match whatever stepSize the passed-in lyapunov's
 * underlying Lorenz was actually constructed with -- this function has
 * no way to check that. handle must be the first handle of the Handles
 * lyapunov was constructed with, since the starting point is uploaded on it.
 *
 * If warmupSteps is nonzero, the reference path is stepped forward that
 * many times before measurement begins, so the trajectory has settled
 * onto the attractor rather than still being in its transient approach
 * from an arbitrary starting point. This matters more for starting
 * points far from the attractor than for nearby ones -- without it,
 * different starting points spend different fractions of a fixed
 * interval budget on an irrelevant transient, which is one of the two
 * reasons different starting points give different estimates (the other
 * is simply not having run enough intervals yet). Pass 0 for no
 * warm-up.
 */
double runLyapunov(
    LyapunovExponent<double>& lyapunov,
    double stepSize,
    size_t numIntervals,
    size_t stepsPerInterval,
    const Real3d& start,
    Handle& handle,
    size_t warmupSteps
) {
    constexpr double epsilon = 1e-8;

    auto initialPoint = Vec<double>::create(std::vector<double>{start.x, start.y, start.z}, handle);

    return lyapunov.compute(
        initialPoint, numIntervals, stepsPerInterval, epsilon, stepSize, warmupSteps, euclideanNorm<double>()
    )[0];
}

/**
 * @brief Prints one CSV-formatted row to standard output.
 */
void writeRow(const std::string& row) {
    std::cout << row << std::endl;
}

} // namespace

/**
 * @brief Generates one convergence table covering three sweeps, printed
 *        to standard output as CSV-formatted rows ready to copy into a
 *        spreadsheet. Every row uses the same ten columns --
 *        sweep,stepSize,stepsPerInterval,numIntervals,timePerInterval,
 *        warmupSteps,x,y,z,lambda -- regardless of which sweep produced
 *        it, so whichever parameter a given sweep holds fixed just
 *        repeats the same value down its column; the sweep column
 *        identifies which study each row belongs to. warmupSteps is 0
 *        for the resolution and sampleCount sweeps (no burn-in) and
 *        nonzero for the startingPoint sweep -- shown explicitly so two
 *        rows with the same displayed x,y,z are never silently different
 *        experiments: a warmed-up and an un-warmed-up run starting from
 *        the same raw point measure from different actual points, and
 *        give different lambda accordingly.
 *
 * Every sweep computes the largest exponent only, on a single handle.
 *
 * Sweep "resolution" refines the RK4 timestep stepSize, holding the
 * renormalization interval's physical duration (timePerInterval =
 * stepsPerInterval * stepSize -- called tau in Hartl's paper) and the
 * number of intervals fixed. Because stepSize is fixed at Lorenz's
 * construction, this sweep rebuilds Lorenz and LyapunovExponent once per
 * stepSize value.
 *
 * Sweep "sampleCount" increases the number of renormalization intervals,
 * holding stepSize and stepsPerInterval fixed. Each interval is one
 * "sample" in Hartl's rescaled-deviation-vector sense (Eq. 2.7-2.8 of
 * "Lyapunov exponents in constrained and unconstrained ordinary
 * differential equations," 2003) -- this sweep is the direct analog of
 * his sigma/sqrt(N) convergence argument, and demonstrates that
 * numIntervals=1000 is not yet converged: the estimate is still rising
 * noticeably between 1000 and 5000 intervals.
 *
 * Sweep "startingPoint" varies the starting point, holding stepSize,
 * stepsPerInterval, and numIntervals fixed, to check that the estimate
 * doesn't depend on where a trajectory starts. numIntervals is raised to
 * 2500 here (matching ComputesLorenzLargestExponent's validated value,
 * rather than the under-converged 1000 used previously), and each
 * starting point is burned in for warmupSteps steps first via
 * runLyapunov()'s warmupSteps argument, so a starting point far from the
 * attractor isn't penalized relative to one that starts close to it.
 *
 * The sampleCount and startingPoint sweeps both use stepSize 0.005, so
 * they share one Lorenz and one LyapunovExponent; that same Lorenz sizes
 * the workspace buffer every sweep reuses.
 *
 * Disabled by default so that running every test stays quick and quiet. Run on demand with
 *   --gtest_also_run_disabled_tests --gtest_filter=ODELyapunov.DISABLED_ConvergenceStudy
 * Expect roughly a minute total across all three sweeps.
 */
TEST(ODELyapunov, DISABLED_ConvergenceStudy) {
    Handles handles(1);
    Handle& handle = handles[0];
    constexpr size_t N = 3;
    constexpr size_t numExponents = 1;
    constexpr double fixedStepSize = 0.005;

    Lorenz<double> fixedEquation(fixedStepSize, handle);

    auto lyapunovBuffer = Mat<double>::create(N, LyapunovExponent<double>::bufferColumns(fixedEquation, numExponents), handle);
    auto lyapunovSingletons = Vec<double>::create(LyapunovExponent<double>::numSingletons(numExponents), handle);
    LyapunovExponent<double> fixedLyapunov(fixedEquation, lyapunovBuffer, lyapunovSingletons, handles);

    const Real3d defaultStart(1.0, 1.0, 1.0);

    writeRow("sweep,stepSize,stepsPerInterval,numIntervals,timePerInterval,warmupSteps,x,y,z,lambda");

    {
        constexpr double timePerInterval = 0.1;
        constexpr size_t numIntervals = 500;

        for (double stepSize = 0.02; stepSize >= 0.00125; stepSize /= 2) {
            size_t stepsPerInterval = std::round(timePerInterval / stepSize);

            Lorenz<double> equation(stepSize, handle);
            LyapunovExponent<double> lyapunov(equation, lyapunovBuffer, lyapunovSingletons, handles);

            double lambda = runLyapunov(
                lyapunov, stepSize, numIntervals, stepsPerInterval, defaultStart, handle, 0
            );

            std::ostringstream row;
            row << "resolution," << std::setprecision(8)
                << stepSize << "," << stepsPerInterval << "," << numIntervals << ","
                << (stepsPerInterval * stepSize) << "," << 0 << ","
                << defaultStart.x << "," << defaultStart.y << "," << defaultStart.z << ","
                << lambda;
            writeRow(row.str());
        }
    }

    double mostRefinedLambda = 0;
    {
        constexpr size_t stepsPerInterval = 20;
        const size_t intervalCounts[] = {100, 250, 500, 1000, 2500, 5000};

        for (size_t intervalCountIndex = 0; intervalCountIndex < std::size(intervalCounts); ++intervalCountIndex) {
            const size_t numIntervals = intervalCounts[intervalCountIndex];
            double lambda = runLyapunov(
                fixedLyapunov, fixedStepSize, numIntervals, stepsPerInterval, defaultStart, handle, 0
            );

            std::ostringstream row;
            row << "sampleCount," << fixedStepSize << "," << stepsPerInterval << "," << numIntervals << ","
                << (stepsPerInterval * fixedStepSize) << "," << 0 << ","
                << defaultStart.x << "," << defaultStart.y << "," << defaultStart.z << ","
                << std::setprecision(8) << lambda;
            writeRow(row.str());

            mostRefinedLambda = lambda;
        }
    }

    {
        constexpr size_t stepsPerInterval = 20;
        constexpr size_t numIntervals = 2500;
        constexpr size_t warmupSteps = 2000;

        const Real3d startingPoints[] = {
            {1.0, 1.0, 1.0},
            {5.0, 5.0, 5.0},
            {-3.0, 4.0, 10.0},
            {0.1, 0.1, 0.1},
            {10.0, -10.0, 20.0}
        };

        for (size_t startingPointIndex = 0; startingPointIndex < std::size(startingPoints); ++startingPointIndex) {
            const Real3d& start = startingPoints[startingPointIndex];
            double lambda = runLyapunov(
                fixedLyapunov, fixedStepSize, numIntervals, stepsPerInterval, start, handle, warmupSteps
            );

            std::ostringstream row;
            row << "startingPoint," << fixedStepSize << "," << stepsPerInterval << "," << numIntervals << ","
                << (stepsPerInterval * fixedStepSize) << "," << warmupSteps << ","
                << start.x << "," << start.y << "," << start.z << ","
                << std::setprecision(8) << lambda;
            writeRow(row.str());
        }
    }

    EXPECT_NEAR(mostRefinedLambda, 0.9056, 0.08);
}

/**
 * @brief Generates a 15x15 grid of (numIntervals, stepsPerInterval) ->
 *        average error from the expected Lyapunov exponent, printed as
 *        CSV rows suitable for a heatmap or 3D surface in a spreadsheet.
 *
 * numIntervals is how many renormalization samples are averaged, and
 * stepsPerInterval is how many RK4 steps pass between renormalizations.
 * stepSize is held constant and small (0.001) rather than swept:
 * ConvergenceStudy's resolution sweep showed no clear trend in the
 * estimate across stepSize from 0.02 down to 0.00125, so the variation
 * worth mapping is in how much sampling is done and how often it
 * happens. A small stepSize means each step covers little physical time
 * (numIntervals * stepsPerInterval * stepSize is the total), so the
 * stepsPerInterval range starts at 30 and runs to 442, giving interval
 * lengths of 0.03 to 0.44 time units; the Lyapunov time for this system
 * is about 1.1, and intervals much shorter than that would leave most
 * of the grid covering too little total time to converge.
 *
 * Both axes have 15 values and grow geometrically, so the grid covers
 * their ranges evenly on a log scale. numIntervals starts at 100 and
 * grows by a factor of 1.3 up to 4000 (the last value is 3896).
 * stepsPerInterval starts at 30 and grows by a factor of 1.22 up to 500
 * (the last value is 442). Both are whole numbers, so each
 * multiplication truncates back to an integer, which keeps each
 * sequence strictly increasing for these starting values.
 *
 * Starting points are drawn fresh, from a normal distribution (mean 0,
 * standard deviation 10, independently per axis), for every one of the
 * three trials at every grid cell -- not reused across cells -- so the
 * grid is dense enough (225 cells) for the underlying trend to read as
 * a gradient despite real cell-to-cell noise. Seeded (42) for
 * reproducibility. Each point is burned in via warmupSteps before being
 * counted; a draw landing very close to the origin (the system's
 * unstable equilibrium) could still need longer than warmupSteps to
 * actually leave it, so a handful of visibly anomalous cells is the
 * symptom to look for, fixed by raising warmupSteps or changing the
 * seed rather than by anything on this grid's two axes.
 *
 * Lorenz and LyapunovExponent are built once, outside both loops, since
 * stepSize never changes; the grid computes the largest exponent only,
 * on a single handle.
 *
 * Disabled by default so that running every test stays quick and quiet. Run on demand with
 *   --gtest_also_run_disabled_tests --gtest_filter=ODELyapunov.DISABLED_ConvergenceSurface
 * Expect roughly three hours, since the larger stepsPerInterval values
 * multiply the step count. If that's too long while iterating,
 * temporarily lowering numRandomStarts or narrowing either axis (the
 * numIntervals upper bound especially) is the quickest way to shorten
 * it -- expect a noisier, less-converged surface in exchange.
 */
TEST(ODELyapunov, DISABLED_ConvergenceSurface) {
    Handles handles(1);
    Handle& handle = handles[0];
    constexpr size_t N = 3;
    constexpr size_t numExponents = 1;
    constexpr double stepSize = 0.001;
    constexpr double expectedLambda = 0.9056;
    constexpr size_t warmupSteps = 2000;
    constexpr size_t numRandomStarts = 3;

    Lorenz<double> equation(stepSize, handle);

    auto lyapunovBuffer = Mat<double>::create(N, LyapunovExponent<double>::bufferColumns(equation, numExponents), handle);
    auto lyapunovSingletons = Vec<double>::create(LyapunovExponent<double>::numSingletons(numExponents), handle);
    LyapunovExponent<double> lyapunov(equation, lyapunovBuffer, lyapunovSingletons, handles);

    std::mt19937 rng(42);
    std::normal_distribution<double> dist(0.0, 10.0);

    writeRow("numIntervals,stepsPerInterval,stepSize,avgLambda,error");

    for (size_t numIntervals = 100; numIntervals <= 4000; numIntervals *= 1.3) {
        for (size_t stepsPerInterval = 30; stepsPerInterval <= 500; stepsPerInterval *= 1.22) {
            double lambdaSum = 0;
            for (size_t randomStartIndex = 0; randomStartIndex < numRandomStarts; ++randomStartIndex) {
                Real3d start(dist(rng), dist(rng), dist(rng));
                lambdaSum += runLyapunov(
                    lyapunov, stepSize, numIntervals, stepsPerInterval,
                    start, handle, warmupSteps
                );
            }
            double avgLambda = lambdaSum / numRandomStarts;
            double error = std::abs(avgLambda - expectedLambda);

            std::ostringstream row;
            row << std::setprecision(8)
                << numIntervals << "," << stepsPerInterval << "," << stepSize << ","
                << avgLambda << "," << error;
            writeRow(row.str());
        }
    }
}
