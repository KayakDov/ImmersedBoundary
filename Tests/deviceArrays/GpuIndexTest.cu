/**
 * @file GpuIndexTest.cu
 * @brief Tests that GpuIndex::switchDevice() puts the thread on its GPU, keeps it there when asked again, that GpuIndex::switchDevice(GpuIndex, Action) runs an action on a GPU and
 * puts the thread back, and that the helper the tests move threads with goes through it.
 *
 * GpuIndex remembers the GPU that each thread is on and does not ask CUDA again, so the remembered GPU is right only while every move of the thread goes through
 * GpuIndex. The tests move threads with cfdtest::moveThreadTo() and nothing else.
 */

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "CfdTestCudaHelpers.cuh"
#include "deviceArrays/headers/Support/GpuIndex.cuh"
#include "resources/MachineResources.h"

namespace {

using cfdtest::gpuOfTheThread;

/// @brief The fixture of the tests that need one GPU, which they skip on a computer that has none.
class GpuIndexSwitching : public cfdtest::RestoresTheCurrentGpu {
protected:
    /// @brief Skips the test unless this computer has a GPU.
    void SetUp() override {
        cfdtest::RestoresTheCurrentGpu::SetUp();
        if (resource_estimate::countGpus() < 1) GTEST_SKIP() << "Needs a GPU.";
    }
};

/// @brief The fixture of the tests that need two GPUs, which they skip on a computer that has fewer.
class GpuIndexSwitchingBetweenTwoGpus : public GpuIndexSwitching {
protected:
    /// @brief Skips the test unless this computer has two GPUs.
    void SetUp() override {
        GpuIndexSwitching::SetUp();
        if (resource_estimate::countGpus() < 2) GTEST_SKIP() << "Needs two GPUs.";
    }
};

}

TEST_F(GpuIndexSwitching, StaysOnTheGpuWhenAskedForItAgain) {
    GpuIndex(0).switchDevice();
    GpuIndex(0).switchDevice();
    EXPECT_EQ(gpuOfTheThread(), 0);
}

TEST_F(GpuIndexSwitchingBetweenTwoGpus, GoesToEachOfTwoGpusInTurn) {
    GpuIndex(0).switchDevice();
    EXPECT_EQ(gpuOfTheThread(), 0);
    GpuIndex(1).switchDevice();
    EXPECT_EQ(gpuOfTheThread(), 1);
    GpuIndex(0).switchDevice();
    EXPECT_EQ(gpuOfTheThread(), 0);
}

TEST_F(GpuIndexSwitchingBetweenTwoGpus, AThreadMovedByTheTestHelperIsKnownToGpuIndexAndGoesBackWhenAskedTo) {
    GpuIndex(0).switchDevice();
    cfdtest::moveThreadTo(1);
    EXPECT_EQ(gpuOfTheThread(), 1);
    GpuIndex(0).switchDevice();
    EXPECT_EQ(gpuOfTheThread(), 0);
}

TEST_F(GpuIndexSwitching, SaysWhichGpuTheThreadIsOn) {
    GpuIndex(0).switchDevice();
    EXPECT_EQ(GpuIndex::current(), GpuIndex(0));
}

TEST_F(GpuIndexSwitchingBetweenTwoGpus, SaysWhichGpuTheThreadIsOnAfterEachMove) {
    for (const size_t gpu : {1, 0, 1}) {
        GpuIndex(gpu).switchDevice();
        EXPECT_EQ(GpuIndex::current(), GpuIndex(gpu));
    }
}

TEST_F(GpuIndexSwitching, AnActionRunsOnTheGpuAndItsResultIsReturned) {
    const int gpu = GpuIndex::switchDevice(GpuIndex(0), [] { return gpuOfTheThread().value_or(-1); });
    EXPECT_EQ(gpu, 0);
}

TEST_F(GpuIndexSwitching, AnActionThatReturnsNothingRunsOnce) {
    int runs = 0;
    GpuIndex::switchDevice(GpuIndex(0), [&runs] { ++runs; });
    EXPECT_EQ(runs, 1);
}

TEST_F(GpuIndexSwitching, AGpuThatDoesNotExistThrowsWithoutRunningTheActionAndTheThreadStays) {
    GpuIndex(0).switchDevice();
    bool ran = false;
    EXPECT_THROW(GpuIndex::switchDevice(GpuIndex(resource_estimate::countGpus()), [&ran] { ran = true; }), std::runtime_error);
    EXPECT_FALSE(ran);
    EXPECT_EQ(gpuOfTheThread(), 0);
    cudaGetLastError();
}

TEST_F(GpuIndexSwitchingBetweenTwoGpus, AnActionRunsOnTheOtherGpuAndThenTheThreadIsBackWhereItWas) {
    GpuIndex(0).switchDevice();
    const int inside = GpuIndex::switchDevice(GpuIndex(1), [] { return gpuOfTheThread().value_or(-1); });
    EXPECT_EQ(inside, 1);
    EXPECT_EQ(gpuOfTheThread(), 0);
}

TEST_F(GpuIndexSwitchingBetweenTwoGpus, TheThreadIsBackWhereItWasWhenTheActionThrows) {
    GpuIndex(1).switchDevice();
    EXPECT_THROW(GpuIndex::switchDevice(GpuIndex(0), [] { throw std::runtime_error("the action failed"); }), std::runtime_error);
    EXPECT_EQ(gpuOfTheThread(), 1);
}

TEST_F(GpuIndexSwitchingBetweenTwoGpus, GpuIndexStillKnowsWhereTheThreadIsAfterAnActionReturns) {
    GpuIndex(0).switchDevice();
    GpuIndex::switchDevice(GpuIndex(1), [] {});
    GpuIndex(1).switchDevice();
    EXPECT_EQ(gpuOfTheThread(), 1);
    GpuIndex(0).switchDevice();
    EXPECT_EQ(gpuOfTheThread(), 0);
}

TEST_F(GpuIndexSwitchingBetweenTwoGpus, ActionsInsideActionsEachPutTheThreadBackWhereItWas) {
    GpuIndex(0).switchDevice();
    const std::vector<int> seen = GpuIndex::switchDevice(GpuIndex(1), [] {
        std::vector<int> gpus{*gpuOfTheThread()};
        gpus.push_back(GpuIndex::switchDevice(GpuIndex(0), [] { return *gpuOfTheThread(); }));
        gpus.push_back(*gpuOfTheThread());
        return gpus;
    });
    EXPECT_EQ(seen, (std::vector<int>{1, 0, 1}));
    EXPECT_EQ(gpuOfTheThread(), 0);
}
