/**
 * @file GpuSystemTest.cu
 * @brief Tests that GpuSystem says what CUDA says about the GPUs of the computer, leaves the calling thread on the GPU it was using, and leaves nothing in CUDA's error state.
 *
 * The tests ask CUDA directly for what GpuSystem is to say, because they check GpuSystem against CUDA. The tests that need one GPU or two skip on a computer that has fewer.
 * Enabling peer access is tested only where two GPUs of the computer can read each other, which is not so on every computer, and GeForce cards do not.
 */

#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "CfdTestCudaHelpers.cuh"
#include "deviceArrays/headers/SimpleArray.h"
#include "deviceArrays/headers/Support/GpuSystem.h"
#include "deviceArrays/headers/handle.h"

namespace {

using cfdtest::gpuOfTheThread;
using cfdtest::moveThreadTo;

/// @return The numbers of the GPUs that CUDA itself counts, which are none if CUDA cannot say.
std::vector<int> gpusAccordingToCuda() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        cudaGetLastError();
        count = 0;
    }
    std::vector<int> gpus(count);
    std::iota(gpus.begin(), gpus.end(), 0);
    return gpus;
}

/// @return The name that CUDA itself gives GPU `device`.
std::string nameAccordingToCuda(int device) {
    cudaDeviceProp properties{};
    EXPECT_EQ(cudaGetDeviceProperties(&properties, device), cudaSuccess);
    return properties.name;
}

/// @return What CUDA itself says of the memory of GPU `device`, asked on that GPU.
GpuSystem::Memory memoryAccordingToCuda(int device) {
    moveThreadTo(device);
    GpuSystem::Memory memory{0, 0};
    EXPECT_EQ(cudaMemGetInfo(&memory.freeBytes, &memory.totalBytes), cudaSuccess);
    return memory;
}

/// @return Whether CUDA itself says that kernels on `reader` can read memory that is on `owner`.
bool cudaSaysCanRead(int reader, int owner) {
    int possible = 0;
    const bool answered = cudaDeviceCanAccessPeer(&possible, reader, owner) == cudaSuccess;
    cudaGetLastError();
    return answered && possible;
}

/// @return Each pair (reader, owner) of different GPUs for which CUDA says that `reader` can read `owner`, or, if `readable` is false, cannot.
std::vector<std::pair<int, int>> pairsAccordingToCuda(bool readable) {
    std::vector<std::pair<int, int>> pairs;
    for (int reader : gpusAccordingToCuda())
        for (int owner : gpusAccordingToCuda())
            if (reader != owner && cudaSaysCanRead(reader, owner) == readable) pairs.emplace_back(reader, owner);
    return pairs;
}

/// @brief The fixture of the tests that need a GPU, which they skip on a computer that has none.
class GpuSystemOnOneGpu : public cfdtest::RestoresTheCurrentGpu {
protected:
    /// @brief Skips the test unless this computer has a GPU.
    void SetUp() override {
        cfdtest::RestoresTheCurrentGpu::SetUp();
        if (gpusAccordingToCuda().size() < 1) GTEST_SKIP() << "Needs a GPU.";
    }
};

/// @brief The fixture of the tests that need two GPUs, which they skip on a computer that has fewer.
class GpuSystemOnTwoGpus : public cfdtest::RestoresTheCurrentGpu {
protected:
    /// @brief Skips the test unless this computer has two GPUs.
    void SetUp() override {
        cfdtest::RestoresTheCurrentGpu::SetUp();
        if (gpusAccordingToCuda().size() < 2) GTEST_SKIP() << "Needs two GPUs.";
    }
};

}

/// @brief Every caller, in every thread, gets the one instance.
TEST(GpuSystemAnywhere, TheInstanceIsTheSameForEveryCaller) {
    const GpuSystem* other = nullptr;
    std::thread([&other] { other = &GpuSystem::instance(); }).join();
    EXPECT_EQ(other, &GpuSystem::instance());
}

/// @brief The instance counts the GPUs that CUDA counts.
TEST(GpuSystemAnywhere, CountsTheGpusThatCudaCounts) {
    EXPECT_EQ(GpuSystem::instance().count(), gpusAccordingToCuda().size());
}

/// @brief The GPUs that the instance counts exist, and the next number does not.
TEST(GpuSystemAnywhere, EachGpuItCountsExistsAndTheNextOneDoesNot) {
    const GpuSystem& gpus = GpuSystem::instance();
    for (size_t gpu = 0; gpu < gpus.count(); ++gpu) EXPECT_TRUE(gpus.exists(GpuIndex(gpu)));
    EXPECT_FALSE(gpus.exists(GpuIndex(gpus.count())));
}

/// @brief A thread is on a GPU exactly when the computer has one.
TEST(GpuSystemAnywhere, ThreadIsOnAGpuExactlyWhenTheComputerHasOne) {
    EXPECT_EQ(GpuSystem::instance().current().has_value(), !gpusAccordingToCuda().empty());
}

/// @brief A GPU that the computer lacks has no name and no memory, reads nothing and is read by nothing.
TEST(GpuSystemAnywhere, AGpuTheComputerLacksHasNoNameNoMemoryAndNoPeers) {
    GpuSystem& gpus = GpuSystem::instance();
    const GpuIndex missing(gpus.count());
    EXPECT_THROW(gpus.nameOf(missing), std::out_of_range);
    EXPECT_THROW(gpus.memoryOf(missing), std::out_of_range);
    EXPECT_FALSE(gpus.canRead(missing, GpuIndex(0)));
    EXPECT_FALSE(gpus.canRead(GpuIndex(0), missing));
}

/// @brief Asking that a GPU the computer lacks read, or be read, is refused.
TEST(GpuSystemAnywhere, AGpuTheComputerLacksCannotBeAllowedToReadOrBeRead) {
    GpuSystem& gpus = GpuSystem::instance();
    const GpuIndex missing(gpus.count());
    EXPECT_THROW(gpus.allowReading(missing, GpuIndex(0)), std::out_of_range);
    EXPECT_THROW(gpus.allowReading(GpuIndex(0), missing), std::out_of_range);
}

/// @brief The thread is on the GPU that the test put it on.
TEST_F(GpuSystemOnOneGpu, SaysWhichGpuTheThreadIsOn) {
    for (int gpu : gpusAccordingToCuda()) {
        moveThreadTo(gpu);
        ASSERT_TRUE(GpuSystem::instance().current().has_value());
        EXPECT_EQ(GpuSystem::instance().current()->index(), static_cast<size_t>(gpu));
    }
}

/// @brief Each GPU has the name that CUDA gives it.
TEST_F(GpuSystemOnOneGpu, NamesEachGpuAsCudaDoes) {
    for (int gpu : gpusAccordingToCuda()) {
        EXPECT_EQ(GpuSystem::instance().nameOf(GpuIndex(gpu)), nameAccordingToCuda(gpu));
        EXPECT_FALSE(GpuSystem::instance().nameOf(GpuIndex(gpu)).empty());
    }
}

/// @brief The total memory of each GPU is the total that CUDA reports.
TEST_F(GpuSystemOnOneGpu, ReportsTheTotalMemoryThatCudaReports) {
    for (int gpu : gpusAccordingToCuda())
        EXPECT_EQ(GpuSystem::instance().memoryOf(GpuIndex(gpu)).totalBytes, memoryAccordingToCuda(gpu).totalBytes);
}

/// @brief The free memory of each GPU is some of its memory, and not none of it, as no program runs on a GPU with no memory.
TEST_F(GpuSystemOnOneGpu, ReportsFreeMemoryThatIsPartOfTheTotal) {
    for (int gpu : gpusAccordingToCuda()) {
        const GpuSystem::Memory memory = GpuSystem::instance().memoryOf(GpuIndex(gpu));
        EXPECT_GT(memory.freeBytes, 0u);
        EXPECT_LE(memory.freeBytes, memory.totalBytes);
    }
}

/// @brief Making an array on a GPU takes its size from the free memory that the instance reports for that GPU, and not from any other.
TEST_F(GpuSystemOnOneGpu, FreeMemoryOfEachGpuFallsByTheSizeOfAnArrayMadeOnIt) {
    const size_t bytes = 64ull << 20;
    for (int device : gpusAccordingToCuda()) {
        const GpuIndex gpu(device);
        Handle hand(gpu);
        const int64_t before = static_cast<int64_t>(GpuSystem::instance().memoryOf(gpu).freeBytes);
        const auto array = SimpleArray<double>::createFilled(bytes / sizeof(double), 0.0, hand);
        hand.synch();
        const int64_t after = static_cast<int64_t>(GpuSystem::instance().memoryOf(gpu).freeBytes);
        EXPECT_GE(before - after, static_cast<int64_t>(bytes * 9 / 10)) << "GPU " << device;
    }
}

/// @brief Asking about the GPUs leaves nothing in CUDA's error state, which a later check of CUDA would take for a fault of its own.
TEST_F(GpuSystemOnOneGpu, AskingLeavesCudaErrorStateClean) {
    const GpuSystem& gpus = GpuSystem::instance();
    for (int gpu : gpusAccordingToCuda()) {
        gpus.nameOf(GpuIndex(gpu));
        gpus.memoryOf(GpuIndex(gpu));
        gpus.canRead(GpuIndex(gpu), GpuIndex(gpu));
        gpus.current();
    }
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

/// @brief A GPU can read its own memory, and being allowed to changes nothing.
TEST_F(GpuSystemOnOneGpu, AGpuReadsItsOwnMemory) {
    for (int gpu : gpusAccordingToCuda()) {
        EXPECT_TRUE(GpuSystem::instance().canRead(GpuIndex(gpu), GpuIndex(gpu)));
        EXPECT_NO_THROW(GpuSystem::instance().allowReading(GpuIndex(gpu), GpuIndex(gpu)));
    }
}

/// @brief Asking about a GPU that the thread is not on leaves the thread on the GPU it was on, and GpuIndex still knows where the thread is.
TEST_F(GpuSystemOnTwoGpus, AskingAboutAnotherGpuLeavesTheThreadWhereItWas) {
    moveThreadTo(0);
    GpuSystem::instance().memoryOf(GpuIndex(1));
    EXPECT_EQ(gpuOfTheThread(), 0);
    moveThreadTo(1);
    EXPECT_EQ(gpuOfTheThread(), 1);
    GpuSystem::instance().memoryOf(GpuIndex(0));
    EXPECT_EQ(gpuOfTheThread(), 1);
    moveThreadTo(0);
    EXPECT_EQ(gpuOfTheThread(), 0);
}

/// @brief Whether one GPU can read another is what CUDA says, for each pair and each direction.
TEST_F(GpuSystemOnTwoGpus, SaysWhetherAGpuCanReadAnotherAsCudaDoes) {
    for (int reader : gpusAccordingToCuda())
        for (int owner : gpusAccordingToCuda())
            if (reader != owner) EXPECT_EQ(GpuSystem::instance().canRead(GpuIndex(reader), GpuIndex(owner)), cudaSaysCanRead(reader, owner));
}

/// @brief A GPU that CUDA says cannot read another is refused, and the refusal leaves the thread where it was and CUDA's error state clean.
TEST_F(GpuSystemOnTwoGpus, AGpuThatCudaSaysCannotReadAnotherIsNotAllowedToAndNothingChanges) {
    const std::vector<std::pair<int, int>> pairs = pairsAccordingToCuda(false);
    if (pairs.empty()) GTEST_SKIP() << "Every pair of GPUs of this computer can read each other.";
    for (const auto& [reader, owner] : pairs) {
        moveThreadTo(owner);
        EXPECT_THROW(GpuSystem::instance().allowReading(GpuIndex(reader), GpuIndex(owner)), std::runtime_error);
        EXPECT_EQ(gpuOfTheThread(), owner);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    }
}

/// @brief A GPU that CUDA says can read another is allowed to, as often as it is asked, with nothing left in CUDA's error state, and CUDA then says that peer access is on.
TEST_F(GpuSystemOnTwoGpus, AllowsWhatCudaAllowsAsOftenAsItIsAsked) {
    const std::vector<std::pair<int, int>> pairs = pairsAccordingToCuda(true);
    if (pairs.empty()) GTEST_SKIP() << "No two GPUs of this computer can read each other.";
    for (const auto& [reader, owner] : pairs) {
        EXPECT_NO_THROW(GpuSystem::instance().allowReading(GpuIndex(reader), GpuIndex(owner)));
        EXPECT_NO_THROW(GpuSystem::instance().allowReading(GpuIndex(reader), GpuIndex(owner)));
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
        moveThreadTo(reader);
        EXPECT_EQ(cudaDeviceEnablePeerAccess(owner, 0), cudaErrorPeerAccessAlreadyEnabled);
        cudaGetLastError();
    }
}
