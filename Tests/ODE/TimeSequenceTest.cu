/**
 * @file TimeSequenceTest.cu
 * @brief Tests for how a path advances through a TimeSequence (src/ODE/TimeSequence.h): by nextPoint() for every step, unless the sequence advances a point by several steps
 * by itself, which it does through advancePoint(). Suite: TimeSequenceTest.
 */

#include "ODE/TimeSequence.h"
#include "deviceArrays/headers/Mat.h"
#include "deviceArrays/headers/Vec.h"
#include "deviceArrays/headers/handle.h"

#include <gtest/gtest.h>
#include <cstddef>

namespace {

/// @brief A sequence that leaves every point as it is, counts its steps, and advances by the default way.
class CountingSequence : public TimeSequence<double> {
public:
    /// @brief Counts the step.
    void nextPoint(const Vec<double>&, Vec<double>, Handle&, Mat<double>) const override { ++steps; }

    mutable size_t steps = 0; ///< How many times nextPoint() was called.
};

/// @brief A counting sequence that advances a point by several steps in one call of its own.
class AdvancingSequence final : public CountingSequence {
public:
    /// @brief Counts the call, and adds the steps that it was asked for to those of the earlier calls.
    void advancePoint(Vec<double>, size_t stepsAsked, Handle&, Mat<double>) const override {
        ++calls;
        stepsAskedInAll += stepsAsked;
    }

    mutable size_t calls = 0;            ///< How many times advancePoint() was called.
    mutable size_t stepsAskedInAll = 0;  ///< The steps that those calls were asked for, added up.
};

}  // namespace

/// A sequence that does not advance by itself takes a step for each step that a path is advanced by.
TEST(TimeSequenceTest, TheDefaultWayToAdvanceTakesOneStepForEachStepAsked) {
    CountingSequence sequence;
    Handle hand;
    Vec<double> point = Vec<double>::create(3, hand);
    sequence.iterator(point, hand, Mat<double>::empty()).advance(5);
    EXPECT_EQ(sequence.steps, 5u);
}

/// Advancing by no steps takes none.
TEST(TimeSequenceTest, AdvancingByNoStepsTakesNone) {
    CountingSequence sequence;
    Handle hand;
    Vec<double> point = Vec<double>::create(3, hand);
    sequence.iterator(point, hand, Mat<double>::empty()).advance(0);
    EXPECT_EQ(sequence.steps, 0u);
}

/// A sequence that advances by itself is asked once for all the steps, and takes none by nextPoint().
TEST(TimeSequenceTest, ASequenceThatAdvancesByItselfIsAskedOnceForAllTheSteps) {
    AdvancingSequence sequence;
    Handle hand;
    Vec<double> point = Vec<double>::create(3, hand);
    sequence.iterator(point, hand, Mat<double>::empty()).advance(7);
    EXPECT_EQ(sequence.calls, 1u);
    EXPECT_EQ(sequence.stepsAskedInAll, 7u);
    EXPECT_EQ(sequence.steps, 0u);
}

/// One step is a call of nextPoint(), whatever the sequence does for several.
TEST(TimeSequenceTest, OneStepIsOneCallOfNextPointWhateverTheSequenceDoesForSeveral) {
    AdvancingSequence sequence;
    Handle hand;
    Vec<double> point = Vec<double>::create(3, hand);
    sequence.iterator(point, hand, Mat<double>::empty()).next();
    EXPECT_EQ(sequence.steps, 1u);
    EXPECT_EQ(sequence.calls, 0u);
}
