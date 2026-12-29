/**
 * @file ZeroMean.cu
 * @ingroup cfd_solver
 * @brief Implementation of subtractMean().
 */

#include "ZeroMean.h"

#include "deviceArrays/headers/SimpleArray.h"
#include "deviceArrays/headers/Singleton.h"

namespace {

/// @brief Puts the mean of `numbers`, negated, into `negativeMean`: the dot product with `weights`, which hold 1/n each, and then a product with -1, both launched on `hand`.
template<typename Real>
void putNegativeMeanIn(Singleton<Real>& negativeMean, const Vec<Real>& numbers, const SimpleArray<Real>& weights, Handle& hand) {
    numbers.mult(weights, negativeMean, &hand);
    negativeMean.mult(GPUScalar<Real>::get(-1, hand), &hand);
}

/**
 * @brief Adds `value` to each of `numbers`, in place, on the stream of `hand`.
 *
 * The stream is passed as a `cudaStream_t` so that the library's add of a single value is the overload chosen, not its matrix add that takes a `Handle`.
 */
template<typename Real>
void addToEach(Vec<Real>& numbers, const Singleton<Real>& value, Handle& hand) {
    const cudaStream_t stream = hand;
    numbers.add(value, numbers, stream);
}

} // namespace

/**
 * The weights and the negated mean are freed when the call ends. The library frees memory with `cudaFree`, which does not wait for the work that is still to use memory that
 * `cudaMallocAsync` gave, so the stream is waited for before they go; without that wait the GPU can take their memory back while the launched kernels still read it.
 */
template<typename Real>
void subtractMean(Vec<Real> numbers, Handle& hand) {
    const SimpleArray<Real> weights = SimpleArray<Real>::createFilled(numbers.size(), Real(1) / static_cast<Real>(numbers.size()), hand);
    Singleton<Real> negativeMean = Singleton<Real>::create(hand);
    putNegativeMeanIn(negativeMean, numbers, weights, hand);
    addToEach(numbers, negativeMean, hand);
    hand.synch();
}

template void subtractMean<double>(Vec<double>, Handle&);
template void subtractMean<float>(Vec<float>, Handle&);
