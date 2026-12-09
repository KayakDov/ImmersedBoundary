/**
 * @file test_largest_grid.cpp
 * @brief GoogleTest verification of what a file that says "find_largest_grid" (program.what_to_do_with_this_file) reports (LargestGrid.h).
 *
 * Nothing here needs a GPU: the computers are described by hand. Each answer is checked against the estimate of ResourceEstimate.h, which the
 * tests of test_resource_estimate.cpp and test_resource_estimate_runs.cu hold to what a real run allocates: the grid that is reported fits, with a tenth of the
 * memory to spare, and the next larger grid does not.
 */
#include <gtest/gtest.h>

#include <algorithm>
#include <sstream>
#include <string>
#include <vector>

#include "LargestGrid.h"
#include "ResourceEstimate.h"
#include "SimulationConfig.h"

using namespace resource_estimate;

namespace {

/// @return A configuration for a grid of these intervals with every field on GPU 0.
SimulationConfig configOf(const XYZ<int>& intervals, Precision precision) {
    SimulationConfig config;
    config.gridIntervals = intervals;
    config.precision = precision;
    config.gpuTemperature = FieldGpuConfig{0, true};
    config.gpuVelocity = XYZ<FieldGpuConfig>(FieldGpuConfig{0, true}, FieldGpuConfig{0, true}, FieldGpuConfig{0, true});
    config.gpuPressure = FieldGpuConfig{0, false};
    config.gpuPotential = FieldGpuConfig{0, false};
    return config;
}

/// @return A computer with one GPU of this much free memory and plenty of everything else.
MachineResources oneGpu(uint64_t freeBytes) {
    const uint64_t plenty = 1ull << 44;
    return {1, {{0, "Test GPU", freeBytes, freeBytes + (1ull << 30)}}, plenty, "/data", plenty};
}

/// @return Whether the file's run on a grid whose longest axis is this long fits the machine with a tenth to spare.
bool fitsAt(const SimulationConfig& config, int longestAxis, const MachineResources& machine) {
    SimulationConfig scaled = config;
    scaled.gridIntervals = scaledGrid(config, longestAxis);
    return fitsWithSpare(estimate(scaled), machine);
}

/// @return The longest axis of a grid.
int longest(const XYZ<int>& n) { return std::max({n.x, n.y, n.z}); }

} // namespace

TEST(LargestGridTest, TheGridThatIsReportedFitsAndTheNextLargerOneDoesNot) {
    for (const Precision precision : {Precision::Double, Precision::Single})
        for (const uint64_t megabytes : {64ull, 1000ull, 24000ull}) {
            const SimulationConfig config = configOf(XYZ<int>(100, 100, 100), precision);
            const MachineResources machine = oneGpu(megabytes << 20);
            const LargestGrid answer = largestGridThatFits(config, machine);
            ASSERT_TRUE(answer.answered && answer.anyFits);
            EXPECT_TRUE(fitsAt(config, longest(answer.intervals), machine)) << megabytes;
            EXPECT_FALSE(fitsAt(config, longest(answer.intervals) + 1, machine)) << megabytes;
        }
}

TEST(LargestGridTest, SinglePrecisionHoldsAGridOfAboutTwiceTheCellsOfDouble) {
    const MachineResources machine = oneGpu(8ull << 30);
    const XYZ<int> d = largestGridThatFits(configOf(XYZ<int>(100, 100, 100), Precision::Double), machine).intervals;
    const XYZ<int> s = largestGridThatFits(configOf(XYZ<int>(100, 100, 100), Precision::Single), machine).intervals;
    const double ratio = (double)s.x * s.y * s.z / ((double)d.x * d.y * d.z);
    EXPECT_GT(ratio, 1.8);
    EXPECT_LT(ratio, 2.2);
}

TEST(LargestGridTest, TheProportionsOfTheFilesGridAreKept) {
    const LargestGrid answer = largestGridThatFits(configOf(XYZ<int>(100, 50, 25), Precision::Double), oneGpu(4ull << 30));
    ASSERT_TRUE(answer.anyFits);
    EXPECT_NEAR((double)answer.intervals.y * 2, (double)answer.intervals.x, 2.0);
    EXPECT_NEAR((double)answer.intervals.z * 4, (double)answer.intervals.x, 4.0);
}

TEST(LargestGridTest, ASmallerGpuHoldsASmallerGrid) {
    const SimulationConfig config = configOf(XYZ<int>(100, 100, 100), Precision::Double);
    EXPECT_LT(longest(largestGridThatFits(config, oneGpu(2ull << 30)).intervals), longest(largestGridThatFits(config, oneGpu(4ull << 30)).intervals));
}

TEST(LargestGridTest, TheGpuThatHoldsLessMemoryLimitsTheGridOfFieldsOnTwoGpus) {
    SimulationConfig config = configOf(XYZ<int>(100, 100, 100), Precision::Double);
    config.gpuPressure = FieldGpuConfig{1, false};
    config.gpuPotential = FieldGpuConfig{1, false};
    const uint64_t plenty = 1ull << 44;
    const MachineResources machine{2, {{0, "A", 8ull << 30, 9ull << 30}, {1, "B", 1ull << 30, 2ull << 30}}, plenty, "/data", plenty};
    const LargestGrid answer = largestGridThatFits(config, machine);
    ASSERT_TRUE(answer.anyFits);
    EXPECT_EQ(answer.limitingGpu, 1);
    EXPECT_LE(answer.bytesOnLimitingGpu * 10, answer.freeBytesOnLimitingGpu * 9);
}

TEST(LargestGridTest, ALackOfComputerMemoryLimitsTheGridToo) {
    const SimulationConfig config = configOf(XYZ<int>(100, 100, 100), Precision::Double);
    MachineResources machine = oneGpu(24ull << 30);
    machine.hostAvailableBytes = 64ull << 20;
    const LargestGrid answer = largestGridThatFits(config, machine);
    ASSERT_TRUE(answer.anyFits);
    EXPECT_EQ(answer.limit, GridLimit::ComputerMemory);
}

TEST(LargestGridTest, AComputerWithoutTheGpuTheFileNamesCannotSay) {
    SimulationConfig config = configOf(XYZ<int>(100, 100, 100), Precision::Double);
    config.gpuPressure = FieldGpuConfig{3, false};
    const LargestGrid answer = largestGridThatFits(config, oneGpu(4ull << 30));
    EXPECT_FALSE(answer.answered);
    EXPECT_NE(answer.whyNot.find("GPU 3"), std::string::npos) << answer.whyNot;
}

TEST(LargestGridTest, AComputerWithoutAGpuCannotSay) {
    const MachineResources none{0, {}, std::nullopt, "/data", std::nullopt};
    const LargestGrid answer = largestGridThatFits(configOf(XYZ<int>(100, 100, 100), Precision::Double), none);
    EXPECT_FALSE(answer.answered);
    EXPECT_FALSE(answer.whyNot.empty());
}

TEST(LargestGridTest, AGpuWithAlmostNoFreeMemoryHoldsNoGrid) {
    const LargestGrid answer = largestGridThatFits(configOf(XYZ<int>(100, 100, 100), Precision::Double), oneGpu(100));
    EXPECT_TRUE(answer.answered);
    EXPECT_FALSE(answer.anyFits);
    EXPECT_NE(renderLargestGrid(configOf(XYZ<int>(100, 100, 100), Precision::Double), oneGpu(100)).find("Not even"), std::string::npos);
}

TEST(LargestGridTest, TheReportSaysTheMaximumNumberOfElementsAndFitsAHundredColumns) {
    const SimulationConfig config = configOf(XYZ<int>(100, 100, 100), Precision::Single);
    const MachineResources machine = oneGpu(8ull << 30);
    const XYZ<int> n = largestGridThatFits(config, machine).intervals;
    std::string digits = std::to_string((uint64_t)(n.x + 1) * (n.y + 1) * (n.z + 1));
    for (int at = (int)digits.size() - 3; at > 0; at -= 3) digits.insert((size_t)at, ",");
    const std::string text = renderLargestGrid(config, machine);
    std::string flat, word;
    std::istringstream words(text);
    while (words >> word) flat += (flat.empty() ? "" : " ") + word;
    EXPECT_NE(flat.find("the maximum number of elements in your mesh is " + digits), std::string::npos) << text;
    std::string line;
    for (const char c : text) {
        if (c == '\n') {
            EXPECT_LE(line.size(), 100u) << line;
            line.clear();
        } else line += c;
    }
}
