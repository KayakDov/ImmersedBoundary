/**
 * @file ParallelForTest.cpp
 * @brief GoogleTest verification of the host loop that runs chunks of work on several threads. Host only; no GPU is needed.
 */

#include <gtest/gtest.h>

#include <atomic>
#include <numeric>
#include <set>
#include <thread>
#include <vector>

#include "ODE/series/util/ParallelFor.h"

using namespace series;

/// Every item is visited exactly once, whatever the number of threads and the size of a chunk.
TEST(ParallelForTest, VisitsEveryItemExactlyOnce) {
    for (size_t threads : {1u, 2u, 5u}) {
        for (size_t chunk : {1u, 7u, 1000u}) {
            std::vector<std::atomic<int>> visits(1003);
            parallelChunks(visits.size(), chunk, threads, [&](size_t first, size_t last, size_t) {
                for (size_t i = first; i < last; ++i) ++visits[i];
            });
            for (size_t i = 0; i < visits.size(); ++i) ASSERT_EQ(visits[i].load(), 1) << "item " << i << " threads " << threads << " chunk " << chunk;
        }
    }
}

/// The worker numbers are below the number of threads, so that each thread can keep a result of its own.
TEST(ParallelForTest, WorkerNumbersAreBelowTheThreadCount) {
    std::vector<std::atomic<int>> used(4);
    parallelChunks(400, 1, 4, [&](size_t, size_t, size_t worker) { ASSERT_LT(worker, 4u); ++used[worker]; });
    int total = 0;
    for (auto& u : used) total += u.load();
    EXPECT_EQ(total, 400);
}

/// A loop over nothing does nothing, and a chunk never runs past the end.
TEST(ParallelForTest, AnEmptyLoopDoesNothingAndTheLastChunkIsCut) {
    bool called = false;
    parallelChunks(0, 4, 3, [&](size_t, size_t, size_t) { called = true; });
    EXPECT_FALSE(called);
    size_t largest = 0;
    parallelChunks(10, 4, 1, [&](size_t, size_t last, size_t) { largest = std::max(largest, last); });
    EXPECT_EQ(largest, 10u);
}

/// The sum of a vector, added up per worker and then together, is the sum of the vector.
TEST(ParallelForTest, PerWorkerResultsAddUp) {
    std::vector<long long> data(10000);
    std::iota(data.begin(), data.end(), 1);
    std::vector<long long> partial(3, 0);
    parallelChunks(data.size(), 64, 3, [&](size_t first, size_t last, size_t worker) {
        for (size_t i = first; i < last; ++i) partial[worker] += data[i];
    });
    EXPECT_EQ(partial[0] + partial[1] + partial[2], 10000LL * 10001 / 2);
}
