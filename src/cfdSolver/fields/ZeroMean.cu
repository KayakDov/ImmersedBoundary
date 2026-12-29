/**
 * @file ZeroMean.cu
 * @ingroup cfd_solver
 * @brief Implementation of subtractMean().
 */

#include "ZeroMean.h"

#include "deviceArrays/headers/SimpleArray.h"
#include "deviceArrays/headers/Singleton.h"

namespace {

/// @return The mean of `numbers`, negated, in a device scalar that `hand` made; the dot product with 1/n that gives it is launched on `hand`.
template<typename Real>
Singleton<Real> negativeMeanOf(const Vec<Real>& numbers, Handle& hand) {
    const SimpleArray<Real> weights = SimpleArray<Real>::createFilled(numbers.size(), Real(1) / static_cast<Real>(numbers.size()), hand);
    Singleton<Real> negativeMean = Singleton<Real>::create(hand);
    numbers.mult(weights, negativeMean, &hand);
    negativeMean.mult(GPUScalar<Real>::get(-1, hand), &hand);
    return negativeMean;
}

} // namespace

/**
 * The stream is passed as a `cudaStream_t` so that the library's add of a single value is the overload chosen, not its matrix add
 * that takes a `Handle`.
 */
template<typename Real>
void subtractMean(Vec<Real> numbers, Handle& hand) {
    const Singleton<Real> negativeMean = negativeMeanOf(numbers, hand);
    const cudaStream_t stream = hand;
    numbers.add(negativeMean, numbers, stream);
}

template void subtractMean<double>(Vec<double>, Handle&);
template void subtractMean<float>(Vec<float>, Handle&);
