/**
 * @file SweepTest.cpp
 * @brief GoogleTest verification, without a GPU, of the loops over the constants of the physics: how many points the ranges make together, which values each point has, in which order the
 * points come, and how a sweep is described. Nothing here needs a GPU.
 */
#include <gtest/gtest.h>

#include <limits>
#include <set>
#include <stdexcept>
#include <vector>

#include "config/Sweep.h"

namespace {

/// @return A sweep over grashof, with the numbers 1, 3 and 5, and hartmann, with 100 and 200.
Sweep grashofAndHartmann() {
    Sweep sweep;
    sweep.set("physics.grashof", ValueRange::of(1, 6, 2));
    sweep.set("physics.hartmann", ValueRange::of(100, 300, 100));
    return sweep;
}

} // namespace

/// A sweep over no constant has one point, at which every constant is what the file says.
TEST(SweepTest, NoRangeMakesOnePointWithNoValues) {
    const Sweep sweep;
    EXPECT_EQ(sweep.points(), 1u);
    EXPECT_TRUE(sweep.axes().empty());
    EXPECT_TRUE(sweep.valuesAt(0).empty());
    EXPECT_EQ(sweep.describePoint(0), "");
    EXPECT_EQ(sweep.describeAxes(), "");
}

/// The points are the product of the numbers of values of the ranges: two ranges of 3 and 2 values make 6 points, and a third of 4 values makes 24.
TEST(SweepTest, ThePointsAreTheProductOfTheNumbersOfValues) {
    Sweep sweep = grashofAndHartmann();
    EXPECT_EQ(sweep.points(), 6u);
    sweep.set("physics.prandtl", ValueRange::of(0.01, 0.05, 0.01));
    EXPECT_EQ(sweep.points(), 24u);
}

/// The first constant is the outermost loop and the last the innermost, so the last changes at every point and the first only when the last has gone through its values.
TEST(SweepTest, TheLastConstantChangesFastest) {
    const Sweep sweep = grashofAndHartmann();
    const std::vector<std::vector<double>> expected = {{1, 100}, {1, 200}, {3, 100}, {3, 200}, {5, 100}, {5, 200}};
    for (size_t point = 0; point < expected.size(); ++point) EXPECT_EQ(sweep.valuesAt(point), expected[point]) << "point " << point + 1;
}

/// Three ranges are a triple loop that visits every combination once.
TEST(SweepTest, ThreeRangesVisitEveryCombinationOnce) {
    Sweep sweep = grashofAndHartmann();
    sweep.set("physics.prandtl", ValueRange::of(0.01, 0.04, 0.01));
    ASSERT_EQ(sweep.points(), 18u);
    EXPECT_EQ(sweep.valuesAt(0), (std::vector<double>{1, 100, 0.01}));
    EXPECT_EQ(sweep.valuesAt(1), (std::vector<double>{1, 100, 0.02}));
    EXPECT_EQ(sweep.valuesAt(17), (std::vector<double>{5, 200, 0.03}));
    std::set<std::vector<double>> seen;
    for (size_t point = 0; point < sweep.points(); ++point) seen.insert(sweep.valuesAt(point));
    EXPECT_EQ(seen.size(), 18u);
}

/// A point past the last is a mistake of the caller, and is refused.
TEST(SweepTest, APointPastTheLastIsRefused) {
    const Sweep sweep = grashofAndHartmann();
    EXPECT_NO_THROW(sweep.valuesAt(5));
    EXPECT_THROW(sweep.valuesAt(6), std::out_of_range);
}

/// Giving a setting a range again replaces its range and keeps its place in the order of the loops; clearing it takes it out.
TEST(SweepTest, ASettingThatIsGivenAgainKeepsItsPlaceAndClearingTakesItOut) {
    Sweep sweep = grashofAndHartmann();
    sweep.set("physics.grashof", ValueRange::of(10, 40, 10));
    ASSERT_EQ(sweep.axes().size(), 2u);
    EXPECT_EQ(sweep.axes().front().setting, "physics.grashof");
    EXPECT_EQ(sweep.points(), 6u);
    sweep.clear("physics.grashof");
    ASSERT_EQ(sweep.axes().size(), 1u);
    EXPECT_EQ(sweep.find("physics.grashof"), nullptr);
    ASSERT_NE(sweep.find("physics.hartmann"), nullptr);
    EXPECT_EQ(sweep.points(), 2u);
}

/// A point is described by its constants and their values, in the order of the loops.
TEST(SweepTest, APointIsDescribedByItsConstants) {
    const Sweep sweep = grashofAndHartmann();
    EXPECT_EQ(sweep.describePoint(0), "physics.grashof = 1, physics.hartmann = 100");
    EXPECT_EQ(sweep.describePoint(3), "physics.grashof = 3, physics.hartmann = 200");
}

/// The ranges are described by how many values each has and which, so that a person sees what the loops are.
TEST(SweepTest, TheRangesAreDescribedByTheirValues) {
    EXPECT_EQ(grashofAndHartmann().describeAxes(), "physics.grashof (3 values: 1, 3, 5) and physics.hartmann (2 values: 100, 200)");
    Sweep one;
    one.set("physics.prandtl", ValueRange::of(0.5, 1, 1));
    EXPECT_EQ(one.describeAxes(), "physics.prandtl (1 value: 0.5)");
}

/// A sweep too large to count says so, as the most that a size can say, rather than a number that wrapped round.
TEST(SweepTest, AnEnormousSweepIsCountedAsTheMostThatASizeCanSay) {
    Sweep sweep;
    for (const char* setting : {"physics.grashof", "physics.prandtl", "physics.hartmann"}) sweep.set(setting, ValueRange::of(0, 2147483647.0, 1));
    EXPECT_EQ(sweep.points(), std::numeric_limits<size_t>::max());
}
