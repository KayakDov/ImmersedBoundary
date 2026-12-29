/**
 * @file EngineSharesTest.cpp
 * @brief GoogleTest verification of how the paths of a measurement of the Lyapunov exponents are shared between the engines that step them, and of how long the busiest engine takes.
 *
 * Nothing here needs a GPU.
 */
#include <gtest/gtest.h>

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "lyapunov/EngineShares.h"
#include "lyapunov/LyapunovPlan.h"

namespace {

using engine_shares::divideEvenly;
using engine_shares::mostPathsOfAnEngine;
using engine_shares::pathsOfEachEngine;
using Shares = std::vector<std::vector<size_t>>;

/// @return Every path that the engines are given, in increasing order.
std::vector<size_t> everyPathGiven(const Shares& shares) {
    std::vector<size_t> paths;
    for (const std::vector<size_t>& share : shares) paths.insert(paths.end(), share.begin(), share.end());
    std::sort(paths.begin(), paths.end());
    return paths;
}

/// @return The numbers 0, 1, ... `count` - 1.
std::vector<size_t> upTo(size_t count) {
    std::vector<size_t> numbers(count);
    for (size_t at = 0; at < count; ++at) numbers[at] = at;
    return numbers;
}

/// Expects no engine of `shares` to have more than one path more than another.
void expectNoEngineToHaveTwoPathsMoreThanAnother(const Shares& shares) {
    const auto [fewest, most] = std::minmax_element(shares.begin(), shares.end(), [](const auto& a, const auto& b) { return a.size() < b.size(); });
    EXPECT_LE(most->size(), fewest->size() + 1);
}

} // namespace

/// Path p goes to engine p % engines, so the engines take the paths in turn.
TEST(EngineSharesTest, PathsGoToTheEnginesInTurn) {
    EXPECT_EQ(pathsOfEachEngine(5, 2), (Shares{{0, 2, 4}, {1, 3}}));
    EXPECT_EQ(pathsOfEachEngine(4, 2), (Shares{{0, 2}, {1, 3}}));
    EXPECT_EQ(pathsOfEachEngine(3, 3), (Shares{{0}, {1}, {2}}));
}

/// One engine takes every path, which is what a measurement without engines does.
TEST(EngineSharesTest, OneEngineTakesEveryPath) {
    EXPECT_EQ(pathsOfEachEngine(4, 1), (Shares{{0, 1, 2, 3}}));
}

/// An engine that is beyond the paths has none, and is still in the list, so that the engines keep their places.
TEST(EngineSharesTest, AnEngineBeyondThePathsHasNone) {
    EXPECT_EQ(pathsOfEachEngine(2, 4), (Shares{{0}, {1}, {}, {}}));
}

/// The first engine has the first path, the unperturbed one, which every other path is measured against and which the warm-up walks, on the GPU that holds the paths.
TEST(EngineSharesTest, TheFirstEngineHasTheFirstPath) {
    for (size_t engines = 1; engines <= 6; ++engines) EXPECT_EQ(pathsOfEachEngine(7, engines).front().front(), 0u) << engines << " engines";
}

/// Every path is given to exactly one engine, and no engine has more than one path more than another, for any number of paths and engines.
TEST(EngineSharesTest, EveryPathIsGivenToOneEngineAndTheSharesDifferByAtMostOne) {
    for (size_t paths = 1; paths <= 13; ++paths)
        for (size_t engines = 1; engines <= paths; ++engines) {
            SCOPED_TRACE(std::to_string(paths) + " paths, " + std::to_string(engines) + " engines");
            const Shares shares = pathsOfEachEngine(paths, engines);
            ASSERT_EQ(shares.size(), engines);
            EXPECT_EQ(everyPathGiven(shares), upTo(paths));
            expectNoEngineToHaveTwoPathsMoreThanAnother(shares);
        }
}

/// The busiest engine has the paths divided by the engines, rounded up, and it is the first engine's share that is that long.
TEST(EngineSharesTest, TheBusiestEngineHasThePathsDividedByTheEnginesRoundedUp) {
    EXPECT_EQ(mostPathsOfAnEngine(5, 2), 3u);
    EXPECT_EQ(mostPathsOfAnEngine(4, 2), 2u);
    EXPECT_EQ(mostPathsOfAnEngine(1, 3), 1u);
    EXPECT_EQ(mostPathsOfAnEngine(0, 3), 0u);
    for (size_t paths = 0; paths <= 13; ++paths)
        for (size_t engines = 1; engines <= 6; ++engines) EXPECT_EQ(mostPathsOfAnEngine(paths, engines), pathsOfEachEngine(paths, engines).front().size()) << paths << " paths, " << engines << " engines";
}

/// Paths divide evenly when they are a multiple of the engines, which is when no engine waits for another.
TEST(EngineSharesTest, PathsDivideEvenlyWhenTheyAreAMultipleOfTheEngines) {
    EXPECT_TRUE(divideEvenly(4, 2));
    EXPECT_TRUE(divideEvenly(3, 3));
    EXPECT_TRUE(divideEvenly(5, 1));
    EXPECT_FALSE(divideEvenly(5, 2));
    EXPECT_FALSE(divideEvenly(2, 4));
}

/// Without an engine there is nobody to take a path, which is a mistake of the caller.
TEST(EngineSharesTest, NoEngineIsRefused) {
    EXPECT_THROW(pathsOfEachEngine(3, 0), std::invalid_argument);
    EXPECT_THROW(mostPathsOfAnEngine(3, 0), std::invalid_argument);
    EXPECT_THROW(divideEvenly(3, 0), std::invalid_argument);
}

/// One engine takes the steps of one solver: the warm-up and every path in every interval.
TEST(EngineSharesTest, OneEngineTakesTheStepsOfOneSolver) {
    const LyapunovPlan plan{2, 100, 5000, 1e-6, 10000, 0};
    EXPECT_EQ(plan.solverStepsOn(1), 10000u + 3u * 100u * 5000u);
    EXPECT_EQ(plan.solverStepsOn(1), plan.solverSteps());
}

/// The busiest of several engines takes the warm-up, which the first takes alone, and its share of the paths in every interval: 3 paths between 2 engines leave 2 for the busiest.
TEST(EngineSharesTest, TheBusiestOfSeveralEnginesTakesTheWarmUpAndItsShareOfThePaths) {
    const LyapunovPlan plan{2, 100, 5000, 1e-6, 10000, 0};
    EXPECT_EQ(plan.solverStepsOn(2), 10000u + 2u * 100u * 5000u);
    EXPECT_EQ(plan.solverStepsOn(3), 10000u + 1u * 100u * 5000u);
}

/// An engine beyond the paths does not shorten the measurement, because the busiest still has a whole path.
TEST(EngineSharesTest, AnEngineBeyondThePathsDoesNotShortenTheMeasurement) {
    const LyapunovPlan plan{2, 100, 5000, 1e-6, 10000, 0};
    EXPECT_EQ(plan.solverStepsOn(4), plan.solverStepsOn(3));
}

/// Even sharing is where engines pay off: 4 paths on 2 engines take half the steps of 4 paths on one, apart from the warm-up.
TEST(EngineSharesTest, PathsThatDivideEvenlyTakeAsManyTimesFewerStepsAsThereAreEngines) {
    const LyapunovPlan plan{3, 10, 100, 1e-6, 0, 0};
    EXPECT_EQ(plan.solverStepsOn(2) * 2, plan.solverStepsOn(1));
    EXPECT_EQ(plan.solverStepsOn(4) * 4, plan.solverStepsOn(1));
}
