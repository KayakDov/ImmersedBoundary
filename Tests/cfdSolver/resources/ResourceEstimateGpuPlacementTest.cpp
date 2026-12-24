/**
 * @file ResourceEstimateGpuPlacementTest.cpp
 * @brief GoogleTest verification of the placement of the six fields over two GPUs that the documentation recommends.
 *
 * The recommendation rests on a measurement on one machine (see README_Alex_CFD_ENGINE.md), which no test can repeat. What these tests hold
 * to is everything the program itself can say about it: that the program's default placement is the recommended one, that it gives each GPU
 * two of the four fields solved with the Thomas algorithm and one of the two solved by eigendecomposition, that the memory estimate puts less
 * on the fullest GPU than the split that was the default before does, and that it asks for fewer copies of the other GPU's fields. The files that
 * place the fields, the default for one GPU and the default for two, are checked against the same recommendation where the default files are tested.
 */
#include <gtest/gtest.h>

#include <algorithm>
#include <map>
#include <string>
#include <vector>

#include "resources/ResourceEstimate.h"
#include "config/SimulationConfig.h"

namespace {

/// @brief The fields of a run, by the name of their section of the file.
const std::vector<std::string> kFields = {"temperature", "velocity.x", "velocity.y", "velocity.z", "pressure", "electric_potential"};

/// @brief The fields that the recommended placement puts on GPU 0; the others go on GPU 1.
const std::vector<std::string> kRecommendedOnGpuZero = {"velocity.x", "velocity.z", "electric_potential"};

/// @return Whether `field` is among the fields that the recommended placement puts on GPU 0.
bool recommendedOnGpuZero(const std::string& field) {
    return std::find(kRecommendedOnGpuZero.begin(), kRecommendedOnGpuZero.end(), field) != kRecommendedOnGpuZero.end();
}

/// @return The settings of the field called `field`, so that the placement can be changed through the name of its section.
FieldGpuConfig& gpuSettingsOf(SimulationConfig& config, const std::string& field) {
    if (field == "temperature") return config.gpuTemperature;
    if (field == "velocity.x") return config.gpuVelocity.x;
    if (field == "velocity.y") return config.gpuVelocity.y;
    if (field == "velocity.z") return config.gpuVelocity.z;
    if (field == "pressure") return config.gpuPressure;
    return config.gpuPotential;
}

/// @return A run on a grid of 64 intervals each way, whose fields are placed as the program places them when the file says nothing, and whose GPUs copy what they read from each other.
SimulationConfig programsDefault() {
    SimulationConfig config;
    config.gridIntervals = XYZ<int>(64, 64, 64);
    config.aspectRatio = 1.0;
    config.widthRatio = 1.0;
    config.grashof = 1000.0;
    config.hartmann = 10.0;
    config.timeStep = 1e-4;
    config.fieldSharing = FieldSharing::Copy;
    return config;
}

/// @return The same run with the split that was the program's default before the recommended placement replaced it: temperature, x velocity and pressure on GPU 0, the rest on GPU 1.
SimulationConfig previousSplit() {
    SimulationConfig config = programsDefault();
    for (const std::string& field : kFields) gpuSettingsOf(config, field).device = (field == "temperature" || field == "velocity.x" || field == "pressure") ? 0 : 1;
    return config;
}

/// @return The same run with the fields placed as the README recommends, each by name, whatever the program's default is.
SimulationConfig recommendedPlacement() {
    SimulationConfig config = programsDefault();
    for (const std::string& field : kFields) gpuSettingsOf(config, field).device = recommendedOnGpuZero(field) ? 0 : 1;
    return config;
}

/// @return The most memory, copies of the other GPU's fields included, that the estimate puts on one GPU.
uint64_t fullestGpu(const SimulationConfig& config) {
    uint64_t most = 0;
    for (const resource_estimate::GpuUse& gpu : resource_estimate::estimate(config).gpus) most = std::max(most, gpu.totalWithCopies());
    return most;
}

/// @return The memory that the estimate puts on all the GPUs together for copies of fields that another GPU holds.
uint64_t copiesOnAllGpus(const SimulationConfig& config) {
    uint64_t total = 0;
    for (const resource_estimate::GpuUse& gpu : resource_estimate::estimate(config).gpus) total += gpu.copyBytes;
    return total;
}

} // namespace

/// Each GPU does two of the four solves by the Thomas algorithm and one of the two solves by eigendecomposition, so neither the cheaper nor the dearer solves crowd onto one GPU.
TEST(GpuPlacementTest, EachGpuOfTheRecommendedPlacementSolvesTwoFieldsByThomasAndOneByEigendecomposition) {
    SimulationConfig config = recommendedPlacement();
    std::map<int, int> thomasFields, eigendecompositionFields;
    for (const std::string& field : kFields) {
        const FieldGpuConfig& settings = gpuSettingsOf(config, field);
        ++(settings.useThomasAlgorithm ? thomasFields : eigendecompositionFields)[settings.device];
    }
    EXPECT_EQ(thomasFields[0], 2);
    EXPECT_EQ(thomasFields[1], 2);
    EXPECT_EQ(eigendecompositionFields[0], 1);
    EXPECT_EQ(eigendecompositionFields[1], 1);
}

/// A file that says nothing about the placement gets the one that measured fastest, so Alex needs to do nothing on a machine with two GPUs.
TEST(GpuPlacementTest, TheProgramsDefaultPlacementIsTheRecommendedOne) {
    SimulationConfig config;
    for (const std::string& field : kFields)
        EXPECT_EQ(gpuSettingsOf(config, field).device, recommendedOnGpuZero(field) ? 0 : 1) << field;
}

/// The estimate puts less on the fullest GPU than the previous split did, so a larger grid fits.
TEST(GpuPlacementTest, TheRecommendedPlacementLeavesTheFullestGpuWithLessMemoryThanThePreviousSplit) {
    EXPECT_LT(fullestGpu(recommendedPlacement()), fullestGpu(previousSplit()));
}

/// The placement asks the GPUs for fewer copies of each other's fields than the previous split did, when the GPUs have to copy.
TEST(GpuPlacementTest, TheRecommendedPlacementNeedsLessMemoryForCopiesThanThePreviousSplit) {
    EXPECT_LT(copiesOnAllGpus(recommendedPlacement()), copiesOnAllGpus(previousSplit()));
}

/// With the copies counted, the two GPUs of the recommended placement hold the same memory, where the previous split left one GPU with an array more.
TEST(GpuPlacementTest, TheRecommendedPlacementLeavesTheTwoGpusWithTheSameMemory) {
    const auto differenceBetweenTheGpus = [](const SimulationConfig& config) {
        const std::vector<resource_estimate::GpuUse> gpus = resource_estimate::estimate(config).gpus;
        EXPECT_EQ(gpus.size(), 2u);
        const uint64_t first = gpus.at(0).totalWithCopies(), second = gpus.at(1).totalWithCopies();
        return first > second ? first - second : second - first;
    };
    const uint64_t oneArray = 64ull * 64ull * 64ull * sizeof(double);
    EXPECT_LT(differenceBetweenTheGpus(recommendedPlacement()), oneArray / 4);
    EXPECT_GT(differenceBetweenTheGpus(previousSplit()), oneArray / 2);
}
