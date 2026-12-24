/**
 * @file ReadyForThreads.h
 * @ingroup cfd_solver
 * @brief Makes GPUs ready to be used from several threads at once, which a measurement of the Lyapunov exponents on several engines and runs made at the same time do.
 */

#ifndef CFDSOLVER_READYFORTHREADS_H
#define CFDSOLVER_READYFORTHREADS_H

#include <vector>

#include "deviceArrays/headers/handle.h"

/**
 * @ingroup cfd_solver
 * @brief What is done on the main thread, before threads are made, so that the threads only read what the library keeps for each GPU.
 *
 * The library fills a table of caches of small constants, one for each type and GPU, the first time a GPU needs a type, and the table is not safe to fill from two threads at once.
 */
namespace ready_for_threads {

/// @brief Fills the caches of the GPU of `hand`, for every type that a solver uses, and waits for it.
void makeReady(Handle& hand);

/**
 * @brief Fills the caches of each GPU of `gpus`, once for each GPU that is listed, and waits for them.
 * @param gpus The indices of the GPUs; a GPU that is listed twice is made ready once. This computer must have each of them.
 */
void makeEachReady(const std::vector<int>& gpus);

} // namespace ready_for_threads

#endif //CFDSOLVER_READYFORTHREADS_H
