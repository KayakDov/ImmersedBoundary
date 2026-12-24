/**
 * @file RandomStartTest.cpp
 * @brief GoogleTest verification, without a GPU, of RandomStart: what text a configuration may write a random start as, what it reads, what it refuses and says of it, and that a
 * start's text reads back to the same start.
 */
#include <gtest/gtest.h>

#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "common/TextChecks.h"
#include "common/ThrownErrors.h"
#include "config/RandomStart.h"

namespace {

using test_errors::invalidArgumentOf;
using test_text::contains;

/// @return What parsing `text` throws, or "" if it does not throw.
std::string refusalOf(const std::string& text) {
    return invalidArgumentOf([&] { RandomStart::parse(text); });
}

}  // namespace

// ------------------------------------------------------------------------------------------------------------------
// What is a random start, and what is a file name
// ------------------------------------------------------------------------------------------------------------------

TEST(RandomStartTest, ATextThatDoesNotBeginWithTheWordOfAShapeAndABracketIsNotARandomStart) {
    for (const char* text : {"start.txt", "", "   ", "uniform", "gaussian", "uniform_start.txt", "uniformity(0, 1)", "gaussian.txt", "data(1).txt", "(0, 1)", "my uniform(0, 1)"}) {
        SCOPED_TRACE(text);
        EXPECT_FALSE(RandomStart::parse(text).has_value());
    }
}

TEST(RandomStartTest, ATextThatBeginsLikeARandomStartAndIsNotAGoodOneIsRefused) {
    for (const char* text : {"uniform(", "uniform()", "gaussian(1", "uniform(1)", "gaussian(1, 2, 3)", "UNIFORM(x)", "uniform (1, 2) and more"}) {
        SCOPED_TRACE(text);
        EXPECT_NE(refusalOf(text), "");
    }
}

// ------------------------------------------------------------------------------------------------------------------
// What it reads
// ------------------------------------------------------------------------------------------------------------------

TEST(RandomStartTest, AUniformStartGivesItsLowAndItsHigh) {
    const std::optional<RandomStart> start = RandomStart::parse("uniform(-1, 2.5)");
    ASSERT_TRUE(start.has_value());
    EXPECT_TRUE(start->isUniform());
    EXPECT_EQ(start->shape(), RandomStart::Shape::Uniform);
    EXPECT_EQ(start->low(), -1.0);
    EXPECT_EQ(start->high(), 2.5);
}

TEST(RandomStartTest, AGaussianStartGivesItsMeanAndItsStandardDeviation) {
    const std::optional<RandomStart> start = RandomStart::parse("gaussian(0, 1e-5)");
    ASSERT_TRUE(start.has_value());
    EXPECT_FALSE(start->isUniform());
    EXPECT_EQ(start->shape(), RandomStart::Shape::Gaussian);
    EXPECT_EQ(start->mean(), 0.0);
    EXPECT_EQ(start->standardDeviation(), 1e-5);
}

TEST(RandomStartTest, SpacesTheCaseOfTheLettersAndFortranExponentsDoNotMatter) {
    EXPECT_EQ(*RandomStart::parse("  Uniform ( 1.0D-06 ,\t2D-6 )  "), RandomStart::uniform(1e-6, 2e-6));
    EXPECT_EQ(*RandomStart::parse("GAUSSIAN(1,2)"), RandomStart::gaussian(1.0, 2.0));
    EXPECT_EQ(*RandomStart::parse("gaussian(-0.5e1,+3)"), RandomStart::gaussian(-5.0, 3.0));
}

TEST(RandomStartTest, ALowEqualToTheHighAndAStandardDeviationOfZeroAreAllowed) {
    EXPECT_EQ(RandomStart::uniform(3.0, 3.0).low(), 3.0);
    EXPECT_EQ(RandomStart::gaussian(3.0, 0.0).standardDeviation(), 0.0);
    EXPECT_EQ(refusalOf("uniform(3, 3)"), "");
    EXPECT_EQ(refusalOf("gaussian(3, 0)"), "");
}

// ------------------------------------------------------------------------------------------------------------------
// What it writes
// ------------------------------------------------------------------------------------------------------------------

TEST(RandomStartTest, TheTextOfAStartIsTheFormWithItsNumbers) {
    EXPECT_EQ(RandomStart::uniform(-1e-6, 1e-6).text(), "uniform(-1e-06, 1e-06)");
    EXPECT_EQ(RandomStart::gaussian(0.0, 0.25).text(), "gaussian(0, 0.25)");
    EXPECT_EQ(RandomStart::uniform(0.1, 0.3).text(), "uniform(0.1, 0.3)");
}

TEST(RandomStartTest, TheTextOfAStartReadsBackToTheSameStart) {
    const std::vector<RandomStart> starts = {RandomStart::uniform(-1e-6, 1e-6), RandomStart::uniform(0.1, 0.3), RandomStart::uniform(-7.0, 123456.0), RandomStart::gaussian(0.0, 1e-5),
                                             RandomStart::gaussian(-2.5, 0.0), RandomStart::gaussian(1e30, 1e-30)};
    for (const RandomStart& start : starts) {
        SCOPED_TRACE(start.text());
        const std::optional<RandomStart> back = RandomStart::parse(start.text());
        ASSERT_TRUE(back.has_value());
        EXPECT_EQ(*back, start);
    }
}

TEST(RandomStartTest, TwoStartsAreTheSameWhenTheirShapesAndNumbersAre) {
    EXPECT_EQ(RandomStart::uniform(0.0, 1.0), RandomStart::uniform(0.0, 1.0));
    EXPECT_NE(RandomStart::uniform(0.0, 1.0), RandomStart::uniform(0.0, 2.0));
    EXPECT_NE(RandomStart::uniform(0.0, 1.0), RandomStart::gaussian(0.0, 1.0));
}

// ------------------------------------------------------------------------------------------------------------------
// What it refuses, and what it says
// ------------------------------------------------------------------------------------------------------------------

TEST(RandomStartTest, AStartWithTheWrongNumberOfNumbersIsRefusedWithTheFormAndTheCount) {
    EXPECT_EQ(refusalOf("uniform(1)"), "uniform(low, high) takes two numbers, but \"uniform(1)\" gives 1.");
    EXPECT_EQ(refusalOf("uniform()"), "uniform(low, high) takes two numbers, but \"uniform()\" gives 0.");
    EXPECT_EQ(refusalOf("gaussian(1, 2, 3)"), "gaussian(mean, standard_deviation) takes two numbers, but \"gaussian(1, 2, 3)\" gives 3.");
}

TEST(RandomStartTest, AStartWithNoClosingBracketIsRefusedWithTheForm) {
    EXPECT_EQ(refusalOf("uniform(1, 2"), "\"uniform(1, 2\" has no closing bracket; write it as uniform(low, high).");
    EXPECT_EQ(refusalOf("gaussian("), "\"gaussian(\" has no closing bracket; write it as gaussian(mean, standard_deviation).");
    EXPECT_EQ(refusalOf("uniform(1, 2) "), "") << "spaces after the bracket are not text after it";
    EXPECT_TRUE(contains(refusalOf("uniform(1, 2) x"), "has no closing bracket"));
}

TEST(RandomStartTest, ANumberThatIsMissingOrNotANumberOrNotFiniteIsRefusedWithTheText) {
    EXPECT_EQ(refusalOf("uniform(a, 2)"), "in \"uniform(a, 2)\", \"a\" is not a finite number.");
    EXPECT_EQ(refusalOf("uniform(1,)"), "in \"uniform(1,)\", a number is missing.");
    EXPECT_EQ(refusalOf("gaussian(,1)"), "in \"gaussian(,1)\", a number is missing.");
    EXPECT_EQ(refusalOf("uniform(1 2, 3)"), "in \"uniform(1 2, 3)\", \"1 2\" is not a finite number.");
    for (const char* text : {"uniform(inf, 2)", "uniform(1, -inf)", "gaussian(nan, 1)", "gaussian(1, infinity)", "uniform(1e999, 2e999)"}) {
        SCOPED_TRACE(text);
        EXPECT_TRUE(contains(refusalOf(text), "is not a finite number")) << refusalOf(text);
    }
}

TEST(RandomStartTest, ALowAboveTheHighAndANegativeStandardDeviationAreRefusedWithTheStart) {
    EXPECT_EQ(refusalOf("uniform(2, 1)"), "uniform(2, 1): low must not be above high.");
    EXPECT_EQ(refusalOf("gaussian(0, -1)"), "gaussian(0, -1): standard_deviation must not be negative.");
}

TEST(RandomStartTest, ARangeThatIsTooWideToHoldItsWidthIsRefused) {
    EXPECT_TRUE(contains(refusalOf("uniform(-1e308, 1e308)"), "the range from low to high is too wide.")) << refusalOf("uniform(-1e308, 1e308)");
    EXPECT_EQ(refusalOf("uniform(-1e307, 1e307)"), "");
}

TEST(RandomStartTest, TheFactoriesRefuseWhatTheTextWouldRefuse) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double infinity = std::numeric_limits<double>::infinity();
    EXPECT_NE(invalidArgumentOf([&] { RandomStart::uniform(nan, 1.0); }), "");
    EXPECT_NE(invalidArgumentOf([&] { RandomStart::uniform(0.0, infinity); }), "");
    EXPECT_NE(invalidArgumentOf([&] { RandomStart::uniform(1.0, 0.0); }), "");
    EXPECT_NE(invalidArgumentOf([&] { RandomStart::gaussian(infinity, 1.0); }), "");
    EXPECT_NE(invalidArgumentOf([&] { RandomStart::gaussian(0.0, -0.5); }), "");
}
