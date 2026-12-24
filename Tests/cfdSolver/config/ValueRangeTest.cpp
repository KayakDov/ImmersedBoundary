/**
 * @file ValueRangeTest.cpp
 * @brief GoogleTest verification, without a GPU, of the range(start, stop, step) notation that the constants of the physics may be given in: which numbers a range counts out, that its stop is
 * never one of them, what it does with steps that are not exact, how it is read and written, and what it refuses and why. Nothing here needs a GPU.
 */
#include <gtest/gtest.h>

#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/TextChecks.h"
#include "common/ThrownErrors.h"
#include "config/ValueRange.h"

namespace {

using test_errors::invalidArgumentOf;
using test_text::contains;

/// @return The numbers that `range` counts out, in order.
std::vector<double> numbersOf(const ValueRange& range) {
    std::vector<double> numbers;
    for (size_t index = 0; index < range.size(); ++index) numbers.push_back(range.at(index));
    return numbers;
}

/// @return What reading `text` as a range says is wrong with it; empty if it is a range or is no range at all.
std::string refusalOf(const std::string& text) {
    return invalidArgumentOf([&] { ValueRange::parse(text); });
}

} // namespace

/// A range starts at its start and adds its step until the next number would reach the stop.
TEST(ValueRangeTest, ACountUpFromTheStartByTheStepStopsBeforeTheStop) {
    EXPECT_EQ(numbersOf(ValueRange::of(1, 10, 2)), (std::vector<double>{1, 3, 5, 7, 9}));
    EXPECT_EQ(numbersOf(ValueRange::of(0.5, 2, 0.5)), (std::vector<double>{0.5, 1, 1.5}));
    EXPECT_EQ(numbersOf(ValueRange::of(0, 10, 3)), (std::vector<double>{0, 3, 6, 9}));
}

/// The stop is never one of the numbers, even when the steps land on it.
TEST(ValueRangeTest, TheStopIsNeverOneOfTheNumbers) {
    EXPECT_EQ(numbersOf(ValueRange::of(1, 9, 2)), (std::vector<double>{1, 3, 5, 7}));
    EXPECT_EQ(numbersOf(ValueRange::of(100, 400, 100)), (std::vector<double>{100, 200, 300}));
    EXPECT_EQ(numbersOf(ValueRange::of(100, 450, 100)), (std::vector<double>{100, 200, 300, 400}));
}

/// A negative step counts down, and the stop is below the start.
TEST(ValueRangeTest, ANegativeStepCountsDown) {
    EXPECT_EQ(numbersOf(ValueRange::of(5, 0, -2)), (std::vector<double>{5, 3, 1}));
    EXPECT_EQ(numbersOf(ValueRange::of(1, -1, -1)), (std::vector<double>{1, 0}));
}

/// A range that has one number is a range, which is how a sweep may keep one value of a constant for now.
TEST(ValueRangeTest, ARangeMayHaveOneNumber) {
    const ValueRange range = ValueRange::of(1, 2, 1);
    EXPECT_EQ(range.size(), 1u);
    EXPECT_EQ(range.first(), 1.0);
    EXPECT_EQ(range.at(0), 1.0);
}

/// A step that is not exact in binary does not make a number past the stop, or lose one before it.
TEST(ValueRangeTest, RoundingInTheStepDoesNotMoveTheStop) {
    EXPECT_EQ(ValueRange::of(0, 0.9, 0.3).size(), 3u);
    EXPECT_EQ(ValueRange::of(0, 0.3, 0.1).size(), 3u);
    EXPECT_EQ(ValueRange::of(0.1, 0.7, 0.2).size(), 3u);
    EXPECT_EQ(ValueRange::of(0, 1, 0.25).size(), 4u);
}

/// Each number is the start plus its position times the step, so a long range does not gather rounding from adding the step over and over.
TEST(ValueRangeTest, EachNumberIsTheStartPlusItsPositionTimesTheStep) {
    const ValueRange range = ValueRange::of(0, 1, 0.1);
    for (size_t index = 0; index < range.size(); ++index) EXPECT_EQ(range.at(index), 0.0 + (double)index * 0.1);
}

/// A position past the last number is a mistake of the caller, and is refused.
TEST(ValueRangeTest, APositionPastTheLastNumberIsRefused) {
    const ValueRange range = ValueRange::of(1, 10, 2);
    EXPECT_NO_THROW(range.at(4));
    EXPECT_THROW(range.at(5), std::out_of_range);
}

/// A range is written as the notation says, with the numbers as the file would write them, and reading what it wrote gives the same range.
TEST(ValueRangeTest, TheTextOfARangeReadsBackAsTheSameRange) {
    for (const ValueRange& range : {ValueRange::of(1, 10, 2), ValueRange::of(0.5, 2, 0.5), ValueRange::of(5, 0, -2), ValueRange::of(1e7, 3e7, 1e7), ValueRange::of(0.01, 0.04, 0.01)}) {
        const std::optional<ValueRange> again = ValueRange::parse(range.text());
        ASSERT_TRUE(again.has_value()) << range.text();
        EXPECT_EQ(*again, range) << range.text();
    }
    EXPECT_EQ(ValueRange::of(1, 10, 2).text(), "range(1, 10, 2)");
}

/// The word may be in any case, and the spaces anywhere between the pieces do not matter.
TEST(ValueRangeTest, CaseAndSpacesDoNotMatter) {
    const ValueRange expected = ValueRange::of(1, 10, 2);
    for (const char* text : {"range(1,10,2)", " RANGE ( 1 , 10 , 2 ) ", "Range(1, 10, 2)", "range (1, 10, 2)", "\trange(1, 10, 2)\t"}) {
        const std::optional<ValueRange> range = ValueRange::parse(text);
        ASSERT_TRUE(range.has_value()) << text;
        EXPECT_EQ(*range, expected) << text;
    }
}

/// Any text that does not begin as a range is no range, and is not refused here, so that its setting can say what it takes in its place.
TEST(ValueRangeTest, ATextThatIsNotWrittenAsARangeIsNoRange) {
    for (const char* text : {"", "abc", "uniform(1, 2)", "ranger(1, 2, 3)", "range", "1", "a range(1, 2, 3)"}) EXPECT_FALSE(ValueRange::parse(text).has_value()) << text;
}

/// Python's range may be given one or two numbers, and this one needs three, which the refusal says.
TEST(ValueRangeTest, ARangeWithoutThreeNumbersIsRefusedWithAHint) {
    const std::string two = refusalOf("range(1, 10)");
    EXPECT_TRUE(contains(two, "takes three numbers, but \"range(1, 10)\" gives 2.")) << two;
    EXPECT_TRUE(contains(two, "Unlike Python's range, this one needs all three: write range(1, 10, 1) to count up by one.")) << two;
    EXPECT_TRUE(contains(refusalOf("range(5)"), "gives 1.")) << refusalOf("range(5)");
    EXPECT_TRUE(contains(refusalOf("range(1, 2, 3, 4)"), "gives 4.")) << refusalOf("range(1, 2, 3, 4)");
}

/// A range that is missing its bracket, or a number, or has a number that is not one, is refused, and the refusal quotes the text.
TEST(ValueRangeTest, AMalformedRangeIsRefusedByQuotingIt) {
    EXPECT_TRUE(contains(refusalOf("range(1, 10, 2"), "\"range(1, 10, 2\" has no closing bracket; write it as range(start, stop, step).")) << refusalOf("range(1, 10, 2");
    EXPECT_TRUE(contains(refusalOf("range(1, x, 2)"), "in \"range(1, x, 2)\", \"x\" is not a finite number.")) << refusalOf("range(1, x, 2)");
    EXPECT_TRUE(contains(refusalOf("range(1, , 2)"), "a number is missing")) << refusalOf("range(1, , 2)");
    EXPECT_TRUE(contains(refusalOf("range(1, 1e999, 1)"), "is not a finite number")) << refusalOf("range(1, 1e999, 1)");
}

/// A step of 0 would never leave the start, which the refusal says.
TEST(ValueRangeTest, AStepOfZeroIsRefused) {
    const std::string refusal = refusalOf("range(1, 10, 0)");
    EXPECT_TRUE(contains(refusal, "the step must not be 0")) << refusal;
}

/// A range whose steps lead away from its stop has no number, and the refusal says which way to count.
TEST(ValueRangeTest, ARangeThatLeadsAwayFromItsStopIsRefusedAndSaysWhichWayToCount) {
    EXPECT_TRUE(contains(refusalOf("range(10, 1, 2)"), "has no values: it counts up from 10 and 1 is below it; give a negative step to count down.")) << refusalOf("range(10, 1, 2)");
    EXPECT_TRUE(contains(refusalOf("range(1, 10, -1)"), "has no values: it counts down from 1 and 10 is above it; give a positive step to count up.")) << refusalOf("range(1, 10, -1)");
}

/// A range that begins at its stop has no number either, because the stop is not one of them.
TEST(ValueRangeTest, ARangeThatBeginsAtItsStopHasNoNumber) {
    EXPECT_TRUE(contains(refusalOf("range(3, 3, 1)"), "the stop is not one of the numbers, so a range that begins at the stop has none")) << refusalOf("range(3, 3, 1)");
}

/// A range of more numbers than a whole number of runs can count is refused, rather than made.
TEST(ValueRangeTest, ARangeOfTooManyNumbersIsRefused) {
    EXPECT_TRUE(contains(refusalOf("range(0, 1e10, 1)"), "has more than 2147483647 values.")) << refusalOf("range(0, 1e10, 1)");
    EXPECT_NO_THROW(ValueRange::of(0, 2147483647.0, 1));
}

/// The numbers of a long range are shown as the first few, three dots and the last, so that a report of a large sweep stays short.
TEST(ValueRangeTest, AShortListOfTheNumbersShowsThemAllAndALongOneTheFirstFewAndTheLast) {
    EXPECT_EQ(ValueRange::of(1, 10, 2).valuesText(8), "1, 3, 5, 7, 9");
    EXPECT_EQ(ValueRange::of(1, 101, 1).valuesText(5), "1, 2, 3, 4, ..., 100");
    EXPECT_EQ(ValueRange::of(1, 9, 1).valuesText(8), "1, 2, 3, 4, 5, 6, 7, 8");
}

/// The three numbers are kept as they were given.
TEST(ValueRangeTest, TheThreeNumbersAreKept) {
    const ValueRange range = ValueRange::of(1, 10, 2);
    EXPECT_EQ(range.first(), 1.0);
    EXPECT_EQ(range.stop(), 10.0);
    EXPECT_EQ(range.step(), 2.0);
    EXPECT_NE(range, ValueRange::of(1, 10, 3));
}
