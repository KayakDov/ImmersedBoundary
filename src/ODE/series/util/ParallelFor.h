#ifndef CUDABANDED_SERIES_PARALLELFOR_H
#define CUDABANDED_SERIES_PARALLELFOR_H

/**
 * @file ParallelFor.h
 * @brief Runs a loop on several host threads.
 */

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <thread>
#include <vector>

namespace series {

/**
 * @brief Takes chunks from `next` until none is left, and calls `body` on each.
 * @param next The index of the first item of the next chunk to hand out; shared by the workers.
 * @param worker The number of the calling thread.
 */
template <class Body>
void takeChunks(std::atomic<size_t>& next, size_t count, size_t chunk, size_t worker, Body&& body) {
    for (size_t first = next.fetch_add(chunk); first < count; first = next.fetch_add(chunk))
        body(first, std::min(count, first + chunk), worker);
}

/**
 * @brief Runs `body` over [0, count) in chunks, on `threads` threads.
 *
 * Chunks are handed out as the threads become free, so a thread that gets cheap chunks takes more of them. The calling thread is one
 * of the workers, and the call returns when all the chunks are done. `body` must not throw.
 *
 * @param count The number of items.
 * @param chunk How many consecutive items one hand-out holds; at least 1.
 * @param threads How many threads work, the calling one included; at least 1.
 * @param body Called as body(first, last, worker) for each chunk [first, last), where `worker` is the number of the thread, from 0
 *        to threads - 1, so that each thread can keep a result of its own.
 */
template <class Body>
void parallelChunks(size_t count, size_t chunk, size_t threads, Body&& body) {
    std::atomic<size_t> next{0};
    std::vector<std::thread> helpers;
    for (size_t worker = 1; worker < threads; ++worker) helpers.emplace_back([&, worker] { takeChunks(next, count, chunk, worker, body); });
    takeChunks(next, count, chunk, 0, body);
    for (std::thread& helper : helpers) helper.join();
}

}  // namespace series

#endif //CUDABANDED_SERIES_PARALLELFOR_H
