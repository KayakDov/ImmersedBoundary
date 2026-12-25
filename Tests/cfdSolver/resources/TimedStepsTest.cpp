/**
 * @file TimedStepsTest.cpp
 * @brief GoogleTest verification, without a GPU, of resource_estimate::timeSteps (SpeedMeasurement.h): the loop that times a few steps, which the rehearsal of a run and the rehearsal
 * of a measurement of the Lyapunov exponents share, so that "check_settings" times either one in the same way.
 *
 * The steps here are counters and sleeps, so what is tested is the loop: how many steps it takes, which of them it times, what it records, and what it refuses.
 */
#include <gtest/gtest.h>

#include <chrono>
#include <stdexcept>
#include <thread>

#include "resources/SpeedMeasurement.h"

using resource_estimate::precisionOfNumbers;
using resource_estimate::SpeedMeasurement;
using resource_estimate::SpeedPlan;
using resource_estimate::timeSteps;

namespace {

/// @return How many steps `timeSteps` takes for `plan` when each step does nothing.
int stepsTakenFor(const SpeedPlan& plan) {
    int taken = 0;
    timeSteps(plan, Precision::Double, [&] { ++taken; });
    return taken;
}

/// Expects `plan` to be refused, and no step to be taken.
void expectRefusedWithoutAStep(const SpeedPlan& plan) {
    int taken = 0;
    EXPECT_THROW(timeSteps(plan, Precision::Double, [&] { ++taken; }), std::invalid_argument);
    EXPECT_EQ(taken, 0);
}

}  // namespace

/// The warm-up steps are taken first and are not timed: a plan of 2 warm-up steps and 3 timed ones takes 5 steps and times 3.
TEST(TimedStepsTest, TheWarmUpStepsAreTakenAndNotTimed) {
    int taken = 0;
    const SpeedMeasurement measurement = timeSteps({2, 3, 3, 0.0}, Precision::Double, [&] { ++taken; });
    EXPECT_EQ(taken, 5);
    EXPECT_EQ(measurement.warmUpSteps, 2);
    EXPECT_EQ(measurement.timedSteps, 3);
}

/// With no seconds to spend, only the fewest steps are timed.
TEST(TimedStepsTest, WithNoSecondsToSpendOnlyTheFewestStepsAreTimed) {
    EXPECT_EQ(stepsTakenFor({1, 2, 20, 0.0}), 1 + 2);
    EXPECT_EQ(stepsTakenFor({0, 1, 1, 0.0}), 1);
}

/// With more seconds to spend than steps that do nothing can use, timing goes on to the most steps, however short they are.
TEST(TimedStepsTest, TimingStopsAtTheMostStepsHoweverShortTheyAre) {
    EXPECT_EQ(stepsTakenFor({0, 1, 4, 1e9}), 4);
    EXPECT_EQ(stepsTakenFor({3, 2, 6, 1e9}), 3 + 6);
}

/// A step that takes time is timed: three steps of 5 ms each give a mean, a fastest and a slowest that are at least 5 ms, and the mean lies between the other two.
TEST(TimedStepsTest, EachTimedStepIsTimedAndTheMeanLiesBetweenTheFastestAndTheSlowest) {
    const SpeedMeasurement measurement = timeSteps({0, 3, 3, 0.0}, Precision::Double, [] { std::this_thread::sleep_for(std::chrono::milliseconds(5)); });
    EXPECT_GE(measurement.fastestStepSeconds, 0.005);
    EXPECT_GE(measurement.secondsPerStep, measurement.fastestStepSeconds - 1e-12);
    EXPECT_LE(measurement.secondsPerStep, measurement.slowestStepSeconds + 1e-12);
    EXPECT_LE(measurement.fastestStepSeconds, measurement.slowestStepSeconds);
}

/// The time of the warm-up steps is not in the figures: warm-up steps that sleep and timed steps that do not leave a mean of nearly nothing.
TEST(TimedStepsTest, TheTimeOfTheWarmUpStepsIsNotInTheFigures) {
    int taken = 0;
    const SpeedMeasurement measurement = timeSteps({2, 3, 3, 0.0}, Precision::Double, [&] {
        if (taken++ < 2) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    });
    EXPECT_LT(measurement.slowestStepSeconds, 0.015);
}

/// The measurement records the precision it was told, and leaves the time of setting up, which the caller knows, at zero.
TEST(TimedStepsTest, ThePrecisionIsRecordedAndTheSettingUpIsLeftToTheCaller) {
    EXPECT_EQ(timeSteps({0, 1, 1, 0.0}, Precision::Single, [] {}).precision, Precision::Single);
    const SpeedMeasurement measurement = timeSteps({0, 1, 1, 0.0}, Precision::Double, [] {});
    EXPECT_EQ(measurement.precision, Precision::Double);
    EXPECT_EQ(measurement.setupSeconds, 0.0);
}

/// A plan that asks for a negative warm-up, no timed step, fewer steps at most than at least, or negative seconds is refused before a step is taken.
TEST(TimedStepsTest, APlanThatAsksForNothingUsableIsRefusedBeforeAnyStepIsTaken) {
    expectRefusedWithoutAStep({-1, 1, 1, 0.0});
    expectRefusedWithoutAStep({0, 0, 1, 0.0});
    expectRefusedWithoutAStep({0, 3, 2, 0.0});
    expectRefusedWithoutAStep({0, 1, 1, -1.0});
}

/// A step that throws ends the rehearsal with its error, as it does for a run.
TEST(TimedStepsTest, AStepThatThrowsEndsTheRehearsalWithItsError) {
    EXPECT_THROW(timeSteps({0, 3, 3, 0.0}, Precision::Double, [] { throw std::runtime_error("a step failed"); }), std::runtime_error);
}

/// The precision of the numbers of a type is the one that a measurement records for it.
TEST(TimedStepsTest, TheNumbersOfAnyTypeHaveThePrecisionThatSpeedMeasurementsRecord) {
    EXPECT_EQ(precisionOfNumbers<float>(), Precision::Single);
    EXPECT_EQ(precisionOfNumbers<double>(), Precision::Double);
}
