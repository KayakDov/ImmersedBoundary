/**
 * @file test_result_batch.cu
 * @brief GoogleTest verification of ResultBatch: after one read() every slot holds what its writer stored, in slot
 * order, including when a writer finishes long after the others and when the writers sit on different GPUs.
 *
 * Needs a real CUDA device. The tests that need two GPUs skip themselves on a machine with one.
 *
 * A late writer is a kernel that busy-waits before it stores. If read() did not wait for that writer's stream, the
 * slot would still hold the value stored before the wait began.
 */
#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <set>
#include <vector>

#include "physics/ResultBatch.h"

namespace {

/// Clock ticks a late writer busy-waits; far longer than the host needs to reach read().
constexpr long long lateTicks = 200000000;

/// Value every slot holds before its writer's real store.
constexpr double placeholder = -1.0;

/// @return The number of CUDA devices; 0 if the query fails.
int deviceCount() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess ? count : 0;
}

/// @return The GPU whose memory holds `devicePointer`.
int gpuHolding(const void* devicePointer) {
    cudaPointerAttributes attributes;
    EXPECT_EQ(cudaSuccess, cudaPointerGetAttributes(&attributes, devicePointer));
    return attributes.device;
}

/// @brief Busy-waits `ticks` clock ticks, then stores `value` in `*target`.
template<typename Real>
__global__ void storeAfterDelay(Real* target, Real value, long long ticks) {
    const long long start = clock64();
    while (clock64() - start < ticks) {
    }
    *target = value;
}

/// @brief Queues on `writer` a store of `value` into slot `index`, which lands `ticks` clock ticks after the stream gets to it.
template<typename Real>
void storeLater(ResultBatch<Real>& batch, size_t index, Handle& writer, Real value, long long ticks) {
    Real* target = batch.slot(index).data();
    storeAfterDelay<Real><<<1, 1, 0, writer>>>(target, value, ticks);
    EXPECT_EQ(cudaSuccess, cudaGetLastError());
}

/// @brief Sets every slot of `batch` to the placeholder, each on its own writer's stream.
template<typename Real>
void fillWithPlaceholder(ResultBatch<Real>& batch, const std::vector<Handle*>& writers) {
    for (size_t index = 0; index < writers.size(); ++index) batch.slot(index).set((Real)placeholder, *writers[index]);
}

/// @return The values 11, 22, 33, ... one per writer.
template<typename Real>
std::vector<Real> expectedValues(size_t count) {
    std::vector<Real> values;
    for (size_t index = 0; index < count; ++index) values.push_back((Real)(11 * (index + 1)));
    return values;
}

} // namespace

TEST(ResultBatchTest, ReadReturnsEachWritersValueInSlotOrder) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    Handle first{GpuIndex(0)}, second{GpuIndex(0)}, third{GpuIndex(0)};
    const std::vector<Handle*> writers{&first, &second, &third};
    ResultBatch<double> batch(writers);
    const std::vector<double> expected = expectedValues<double>(writers.size());
    for (size_t index = 0; index < writers.size(); ++index) storeLater(batch, index, *writers[index], expected[index], 0);
    EXPECT_EQ(batch.read(), expected);
}

TEST(ResultBatchTest, ReadWorksInSinglePrecisionToo) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    Handle first{GpuIndex(0)}, second{GpuIndex(0)};
    const std::vector<Handle*> writers{&first, &second};
    ResultBatch<float> batch(writers);
    const std::vector<float> expected = expectedValues<float>(writers.size());
    for (size_t index = 0; index < writers.size(); ++index) storeLater(batch, index, *writers[index], expected[index], 0);
    EXPECT_EQ(batch.read(), expected);
}

TEST(ResultBatchTest, ReadWaitsForAWriterThatFinishesLate) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    for (size_t lateWriter = 0; lateWriter < 5; ++lateWriter) {
        Handle a{GpuIndex(0)}, b{GpuIndex(0)}, c{GpuIndex(0)}, d{GpuIndex(0)}, e{GpuIndex(0)};
        const std::vector<Handle*> writers{&a, &b, &c, &d, &e};
        ResultBatch<double> batch(writers);
        const std::vector<double> expected = expectedValues<double>(writers.size());
        fillWithPlaceholder(batch, writers);
        for (size_t index = 0; index < writers.size(); ++index)
            storeLater(batch, index, *writers[index], expected[index], index == lateWriter ? lateTicks : 0);
        EXPECT_EQ(batch.read(), expected) << "writer " << lateWriter << " was the late one";
    }
}

TEST(ResultBatchTest, ReadWaitsForTwoLateWritersThatShareAStream) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    Handle a{GpuIndex(0)}, b{GpuIndex(0)};
    const std::vector<Handle*> writers{&a, &b, &b, &a};
    ResultBatch<double> batch(writers);
    const std::vector<double> expected = expectedValues<double>(writers.size());
    fillWithPlaceholder(batch, writers);
    for (size_t index = 0; index < writers.size(); ++index)
        storeLater(batch, index, *writers[index], expected[index], index == 1 || index == 3 ? lateTicks : 0);
    EXPECT_EQ(batch.read(), expected);
}

TEST(ResultBatchTest, ASecondReadSeesTheNewValues) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    Handle first{GpuIndex(0)}, second{GpuIndex(0)};
    const std::vector<Handle*> writers{&first, &second};
    ResultBatch<double> batch(writers);
    for (size_t index = 0; index < writers.size(); ++index) storeLater(batch, index, *writers[index], 1.0 + (double)index, 0);
    EXPECT_EQ(batch.read(), (std::vector<double>{1.0, 2.0}));
    for (size_t index = 0; index < writers.size(); ++index) storeLater(batch, index, *writers[index], 30.0 + (double)index, lateTicks);
    EXPECT_EQ(batch.read(), (std::vector<double>{30.0, 31.0}));
}

TEST(ResultBatchTest, EverySlotIsItsOwnSpotInMemory) {
    if (deviceCount() < 1) GTEST_SKIP() << "needs a CUDA device";
    Handle first{GpuIndex(0)}, second{GpuIndex(0)}, third{GpuIndex(0)}, fourth{GpuIndex(0)};
    const std::vector<Handle*> writers{&first, &second, &third, &fourth};
    ResultBatch<double> batch(writers);
    std::set<const double*> spots;
    for (size_t index = 0; index < writers.size(); ++index) spots.insert(batch.slot(index).data());
    EXPECT_EQ(spots.size(), writers.size());
}

TEST(ResultBatchTest, ASlotLivesOnItsWritersGpuAndReadGathersFromEveryGpu) {
    if (deviceCount() < 2) GTEST_SKIP() << "needs two GPUs";
    Handle a{GpuIndex(0)}, b{GpuIndex(1)}, c{GpuIndex(0)}, d{GpuIndex(1)};
    const std::vector<Handle*> writers{&a, &b, &c, &d};
    ResultBatch<double> batch(writers);
    const std::vector<int> gpus{0, 1, 0, 1};
    for (size_t index = 0; index < writers.size(); ++index) EXPECT_EQ(gpuHolding(batch.slot(index).data()), gpus[index]);
    const std::vector<double> expected = expectedValues<double>(writers.size());
    fillWithPlaceholder(batch, writers);
    for (size_t index = 0; index < writers.size(); ++index)
        storeLater(batch, index, *writers[index], expected[index], index == 1 ? lateTicks : 0);
    EXPECT_EQ(batch.read(), expected);
}

TEST(ResultBatchTest, ReadWaitsForALateWriterOnEachOfTwoGpus) {
    if (deviceCount() < 2) GTEST_SKIP() << "needs two GPUs";
    Handle a{GpuIndex(1)}, b{GpuIndex(0)}, c{GpuIndex(1)}, d{GpuIndex(0)}, e{GpuIndex(0)};
    const std::vector<Handle*> writers{&a, &b, &c, &d, &e};
    ResultBatch<double> batch(writers);
    const std::vector<double> expected = expectedValues<double>(writers.size());
    fillWithPlaceholder(batch, writers);
    for (size_t index = 0; index < writers.size(); ++index)
        storeLater(batch, index, *writers[index], expected[index], index == 2 || index == 4 ? lateTicks : 0);
    EXPECT_EQ(batch.read(), expected);
}
