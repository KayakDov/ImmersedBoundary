/**
 * @file SettledEstimatesTest.cpp
 * @brief Tests for src/ODE/SettledEstimates.h: the rule that says when a measurement may end because its estimates have stopped moving, and the latest estimates that it compares. Suite: ODESettledEstimates.
 */

#include "ODE/SettledEstimates.h"

#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

/// @return A rule that compares `compared` estimates, kept every `every` intervals, which have settled when they differ by less than `tolerance`.
SettlingRule ruleOf(size_t every, size_t compared, double tolerance) { return {every, compared, tolerance}; }

/// @return Estimates of one number, kept under `rule`, that have been given `values` in that order.
SettledEstimates<double> holding(const SettlingRule& rule, const std::vector<double>& values) {
    SettledEstimates<double> estimates(rule);
    for (const double value : values) estimates.add({value});
    return estimates;
}

}

TEST(ODESettledEstimates, ARuleNeedsAnEstimateEveryIntervalOrLessOftenTwoToCompareAndAPositiveTolerance) {
    EXPECT_NO_THROW(ruleOf(1, 2, 1e-9).requireUsable());
    EXPECT_THROW(ruleOf(0, 2, 1e-3).requireUsable(), std::invalid_argument);
    EXPECT_THROW(ruleOf(1, 1, 1e-3).requireUsable(), std::invalid_argument);
    EXPECT_THROW(ruleOf(1, 0, 1e-3).requireUsable(), std::invalid_argument);
}

TEST(ODESettledEstimates, AToleranceThatIsNotAPositiveNumberIsRefused) {
    for (const double tolerance : {0.0, -1e-3, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(ruleOf(10, 3, tolerance).requireUsable(), std::invalid_argument) << tolerance;
}

TEST(ODESettledEstimates, ARuleThatCannotBeUsedIsRefusedWhenTheEstimatesAreMade) {
    EXPECT_THROW(SettledEstimates<double>(ruleOf(0, 3, 1e-3)), std::invalid_argument);
}

TEST(ODESettledEstimates, AnEstimateIsKeptAfterEveryMultipleOfTheSpacing) {
    const SettlingRule rule = ruleOf(100, 10, 1e-3);
    EXPECT_FALSE(rule.looksAfter(99));
    EXPECT_TRUE(rule.looksAfter(100));
    EXPECT_FALSE(rule.looksAfter(150));
    EXPECT_TRUE(rule.looksAfter(1000));
    EXPECT_TRUE(SettledEstimates<double>(rule).looksAfter(200));
}

TEST(ODESettledEstimates, EveryIntervalIsALookWhenTheSpacingIsOne) {
    for (size_t intervals = 1; intervals < 6; ++intervals) EXPECT_TRUE(ruleOf(1, 2, 1e-3).looksAfter(intervals)) << intervals;
}

TEST(ODESettledEstimates, TheFewestIntervalsToSettleAreTheEstimatesComparedTimesTheSpacing) {
    EXPECT_EQ(ruleOf(100, 10, 1e-3).fewestIntervalsToSettle(), 1000u);
    EXPECT_EQ(ruleOf(1, 2, 1e-3).fewestIntervalsToSettle(), 2u);
}

TEST(ODESettledEstimates, NothingIsSettledBeforeEveryEstimateThatIsComparedIsHeld) {
    const SettlingRule rule = ruleOf(10, 3, 1e-3);
    EXPECT_FALSE(SettledEstimates<double>(rule).settled());
    EXPECT_FALSE(holding(rule, {0.5}).settled());
    EXPECT_FALSE(holding(rule, {0.5, 0.5}).settled());
    EXPECT_TRUE(holding(rule, {0.5, 0.5, 0.5}).settled());
}

TEST(ODESettledEstimates, EstimatesThatDifferByLessThanTheToleranceAreSettled) {
    EXPECT_TRUE(holding(ruleOf(10, 3, 1e-3), {0.5000, 0.5004, 0.5007}).settled());
    EXPECT_FALSE(holding(ruleOf(10, 3, 1e-3), {0.5000, 0.5004, 0.5013}).settled());
}

TEST(ODESettledEstimates, EstimatesThatDifferByExactlyTheToleranceAreNotSettled) {
    EXPECT_FALSE(holding(ruleOf(10, 2, 0.25), {1.0, 1.25}).settled());
    EXPECT_TRUE(holding(ruleOf(10, 2, 0.25), {1.0, 1.2}).settled());
}

TEST(ODESettledEstimates, TheLargestAndTheSmallestAreComparedAndNotTheFirstAndTheLast) {
    EXPECT_FALSE(holding(ruleOf(10, 3, 1e-3), {1.0, 5.0, 1.0}).settled());
    EXPECT_FALSE(holding(ruleOf(10, 3, 1e-3), {5.0, 1.0, 3.0}).settled());
}

TEST(ODESettledEstimates, OnlyTheLatestEstimatesAreComparedSoAnOldDifferenceSlidesOut) {
    const SettlingRule rule = ruleOf(10, 3, 1e-3);
    EXPECT_FALSE(holding(rule, {0.9, 0.5, 0.5}).settled());
    EXPECT_TRUE(holding(rule, {0.9, 0.5, 0.5, 0.5}).settled()) << "the window holds the latest three now";
}

TEST(ODESettledEstimates, EveryNumberMustSettleAndNotOnlyTheOneThatMovesLeast) {
    SettledEstimates<double> estimates(ruleOf(10, 2, 1e-3));
    estimates.add({0.5, 0.1, -3.0});
    estimates.add({0.5, 0.1, -3.2});
    EXPECT_FALSE(estimates.settled()) << "the third number moved by 0.2";
    estimates.add({0.5, 0.1, -3.2});
    EXPECT_TRUE(estimates.settled()) << "the window holds the last two estimates, which agree";
}

TEST(ODESettledEstimates, EachNumberIsJudgedByItselfAndOnlyAWholeWindowCanSettleOne) {
    SettledEstimates<double> estimates(ruleOf(10, 2, 1e-3));
    EXPECT_TRUE(estimates.settledNumbers().empty());
    estimates.add({0.5, 0.1, -3.0});
    EXPECT_EQ(estimates.settledNumbers(), (std::vector<bool>{false, false, false})) << "one estimate is not a window";
    estimates.add({0.5, 0.1, -3.2});
    EXPECT_EQ(estimates.settledNumbers(), (std::vector<bool>{true, true, false}));
    EXPECT_FALSE(estimates.settled());
}

TEST(ODESettledEstimates, TheSpreadOfANumberIsTheLargestOfItsEstimatesLessTheSmallest) {
    SettledEstimates<double> estimates(ruleOf(10, 3, 1e-3));
    estimates.add({1.0, -2.0});
    estimates.add({3.0, -2.5});
    estimates.add({2.0, -1.0});
    const std::vector<double> spread = estimates.spread();
    ASSERT_EQ(spread.size(), 2u);
    EXPECT_DOUBLE_EQ(spread[0], 2.0);
    EXPECT_DOUBLE_EQ(spread[1], 1.5);
}

TEST(ODESettledEstimates, TheSpreadIsOverTheEstimatesThatAreHeldEvenBeforeEveryOneIsThere) {
    SettledEstimates<double> estimates(ruleOf(10, 5, 1e-3));
    EXPECT_TRUE(estimates.spread().empty());
    estimates.add({1.0});
    estimates.add({1.5});
    EXPECT_DOUBLE_EQ(estimates.spread().at(0), 0.5);
    EXPECT_FALSE(estimates.settled());
}

TEST(ODESettledEstimates, AnEstimateWithAnotherCountOfNumbersIsRefused) {
    SettledEstimates<double> estimates(ruleOf(10, 3, 1e-3));
    estimates.add({1.0, 2.0});
    EXPECT_THROW(estimates.add({1.0}), std::invalid_argument);
    EXPECT_THROW(estimates.add({1.0, 2.0, 3.0}), std::invalid_argument);
    EXPECT_NO_THROW(estimates.add({1.0, 2.0}));
}

TEST(ODESettledEstimates, EstimatesInSinglePrecisionAreComparedInDouble) {
    SettledEstimates<float> estimates(ruleOf(10, 2, 1e-3));
    estimates.add({0.1f});
    estimates.add({0.1004f});
    EXPECT_NEAR(estimates.spread().at(0), 0.0004, 1e-7);
    EXPECT_TRUE(estimates.settled());
}
