#ifndef CUDABANDED_SERIES_DELAYEMBEDDING_H
#define CUDABANDED_SERIES_DELAYEMBEDDING_H

/**
 * @file DelayEmbedding.h
 * @brief A recorded signal read as delay vectors, which is how one signal stands in for the whole state of the system (Takens).
 */

#include <cstddef>
#include <vector>

#include "SignalScales.h"

namespace series {

/// @brief How a signal is thinned and delayed before its vectors are compared.
struct EmbeddingChoice {
    double delayTime;          ///< The time between the coordinates of a vector.
    double samplesPerDelay;    ///< About how many samples of the thinned signal one delay spans.
    size_t maxDimension;       ///< The largest dimension the vectors will be given.
    size_t maxPoints;          ///< The most samples of the thinned signal that are kept.
    double theilerDecays;      ///< Vectors closer in time than this many decorrelation times are never compared.
};

/**
 * @brief The thinned, normalised signal and the numbers that turn it into delay vectors.
 *
 * Vector i of dimension m is (z[i], z[i + delay], ..., z[i + (m - 1) delay]), so the vectors are never stored: they are read out of
 * the one signal.
 */
struct DelayEmbedding {
    std::vector<float> z;   ///< The thinned signal, with zero mean and unit standard deviation.
    size_t delay;           ///< The delay in samples of `z`, at least 1.
    size_t maxDimension;    ///< The largest dimension of the vectors.
    size_t stride;          ///< How many recorded rows one sample of `z` steps over.
    double step;            ///< The time between samples of `z`.
    size_t theiler;         ///< Vectors whose indices differ by this much or less are never compared.
    size_t usedRows;        ///< How many recorded rows the samples of `z` come from.

    /// @return How many vectors of the largest dimension the signal holds.
    size_t vectors() const { return z.size() - (maxDimension - 1) * delay; }
};

/**
 * @param x The recorded signal.
 * @param recordedStep The time between its rows.
 * @param scales Its scales.
 * @param choice How to thin and delay it.
 * @return The embedding: every `stride`-th row, the stride chosen so that a delay spans about `samplesPerDelay` samples, then
 *         raised so that no more than `maxPoints` samples are kept, but never so far that a delay spans fewer than four.
 * @throws UnsuitableSignal if fewer than 100 vectors are left.
 */
DelayEmbedding makeEmbedding(const std::vector<double>& x, double recordedStep, const SignalScales& scales, const EmbeddingChoice& choice);

}  // namespace series

#endif //CUDABANDED_SERIES_DELAYEMBEDDING_H
