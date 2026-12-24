/**
 * @file ReadyForThreads.cu
 * @ingroup cfd_solver
 * @brief Implementation of ReadyForThreads.h.
 */

#include "ReadyForThreads.h"

#include <cstdint>
#include <set>

#include "deviceArrays/headers/Handles.h"
#include "deviceArrays/headers/Singleton.h"

namespace ready_for_threads {

namespace {

/// @brief Makes the cache of small constants, which the library keeps for each type and GPU, for every type, on the GPU of `hand`.
template<typename... Types>
void makeScalarCaches(Handle& hand) {
    (GPUScalar<Types>::get(0, hand), ...);
}

} // namespace

void makeReady(Handle& hand) {
    makeScalarCaches<int32_t, size_t, float, double, unsigned char, uint32_t, int64_t>(hand);
    hand.synch();
}

void makeEachReady(const std::vector<int>& gpus) {
    for (const int gpu : std::set<int>(gpus.begin(), gpus.end())) {
        Handles hands(1, GpuIndex((size_t)gpu));
        makeReady(hands[0]);
    }
}

} // namespace ready_for_threads
