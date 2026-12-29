/**
 * @file ZeroMean.h
 * @ingroup cfd_solver
 * @brief Takes the mean out of an array of numbers.
 */

#ifndef CFDSOLVER_ZEROMEAN_H
#define CFDSOLVER_ZEROMEAN_H

#include "deviceArrays/headers/Vec.h"
#include "deviceArrays/headers/handle.h"

/**
 * @ingroup cfd_solver
 * @brief Subtracts the mean of `numbers` from each of them, on the stream of `hand`, and returns when the stream has done it.
 *
 * The mean is a dot product with an array of 1/n, which the call makes on the stream and frees once the stream has finished with it, so the host never reads a number but does wait
 * for the stream; work that was on the stream before the call is waited for too. What this removes from an array is its part along the constant array: the differences between the
 * numbers stay as they are.
 * @tparam Real Floating-point type.
 * @param numbers At least one number, on the GPU of `hand`; changed in place. A part of a longer array may be given, and the rest is left alone.
 * @param hand Carries the work.
 */
template<typename Real>
void subtractMean(Vec<Real> numbers, Handle& hand);

#endif //CFDSOLVER_ZEROMEAN_H
