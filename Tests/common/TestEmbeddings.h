#ifndef CUDABANDED_TESTEMBEDDINGS_H
#define CUDABANDED_TESTEMBEDDINGS_H

/**
 * @file TestEmbeddings.h
 * @brief The delay embeddings that the tests of the series analysis share.
 */

#include <cstddef>
#include <utility>
#include <vector>

#include "ODE/series/embedding/DelayEmbedding.h"
#include "ODE/series/input/RecordedSeries.h"

namespace test_signals {

/**
 * @param s The recorded signals.
 * @param column The signal, counted from 0.
 * @param maxDimension The largest dimension of the vectors.
 * @param maxPoints The most samples of the thinned signal that are kept.
 * @return The embedding of the signal with the delay 1.5 decorrelation times, 10 samples to a delay, and vectors less than 3 decorrelation times apart never compared.
 * @throws UnsuitableSignal if the signal has no scales or too few vectors.
 */
inline series::DelayEmbedding embeddingOf(const RecordedSeries& s, size_t column, size_t maxDimension, size_t maxPoints) {
    const series::SignalScales scales = series::findScales(s.signal(column), s.step());
    return series::makeEmbedding(s.signal(column), s.step(), scales, {1.5 * scales.decorrelationTime, 10, maxDimension, maxPoints, 3.0});
}

/**
 * @param z The samples, which are used as they are.
 * @param dimension The coordinates of a vector.
 * @param delay The samples between the coordinates of a vector.
 * @param theiler Vectors whose indices differ by this much or less are never compared.
 * @return The embedding of `z`, with every sample used (a stride of 1) and one time unit between samples, whose delay, largest dimension and Theiler window are the arguments.
 */
inline series::DelayEmbedding embeddingOfSamples(std::vector<float> z, size_t dimension, size_t delay, size_t theiler) {
    const size_t rows = z.size();
    return {std::move(z), delay, dimension, 1, 1.0, theiler, rows};
}

}  // namespace test_signals

#endif  // CUDABANDED_TESTEMBEDDINGS_H
