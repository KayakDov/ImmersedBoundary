#ifndef CUDABANDED_SERIES_CORRELATIONDIMENSION_H
#define CUDABANDED_SERIES_CORRELATIONDIMENSION_H

/**
 * @file CorrelationDimension.h
 * @brief The correlation dimension of the attractor behind a recorded signal (Grassberger and Procaccia, 1983).
 */

#include <cstdint>
#include <vector>

#include "../embedding/DelayEmbedding.h"

namespace series {

constexpr int kSubBinsPerOctave = 8;                                    ///< Bins per doubling of a squared distance.
constexpr int kLowestExponent = -28;                                    ///< The smallest squared distance that is told apart is 2 to this power.
constexpr int kOctaves = 29;                                            ///< The squared distances counted run from 2^-28 up to 2^1.
constexpr size_t kBins = static_cast<size_t>(kOctaves * kSubBinsPerOctave);  ///< The number of bins of squared distance.

/// @param b A bin of squared distance.
/// @return The distance at the upper edge of the bin: the pairs counted up to and including the bin are closer than this.
double binUpperRadius(size_t b);

/**
 * @brief How many pairs of delay vectors lie closer than each distance, for every dimension of the vectors at once.
 *
 * Distances are Euclidean, in units of the standard deviation of the signal. A squared distance is put in a bin by its floating
 * point exponent and its first three mantissa bits, so counting a pair costs a shift, not a logarithm.
 */
struct CorrelationSums {
    size_t maxDimension;                   ///< The largest dimension of the vectors.
    std::uint64_t pairs = 0;               ///< The number of pairs that were examined.
    std::vector<std::uint64_t> counts;     ///< counts[(m - 1) * kBins + b] pairs in dimension m have their squared distance in bin b.

    /// @param maxDimension The largest dimension of the vectors.
    explicit CorrelationSums(size_t maxDimension) : maxDimension(maxDimension), counts(maxDimension * kBins, 0) {}

    /// @brief Adds the counts of `other`, which was made with the same dimension.
    void add(const CorrelationSums& other);
};

/**
 * @brief Counts the pairs of delay vectors.
 *
 * Each of `references` vectors, spread evenly along the signal, is paired with every vector that is more than the Theiler window
 * away from it in time. Pairs farther apart than `maxRadius` in some dimension are dropped from that dimension up, which is where
 * most of the work is saved.
 *
 * @param e The embedding.
 * @param references How many reference vectors; at most the number of vectors.
 * @param maxRadius The largest distance that is counted, at most 2.
 * @param threads How many threads work.
 * @return The counts.
 */
CorrelationSums countPairs(const DelayEmbedding& e, size_t references, double maxRadius, size_t threads);

/// @brief How the scaling region of a correlation sum is found.
struct ScalingSettings {
    std::uint64_t minPairs;   ///< The scaling region starts where at least this many pairs lie closer.
    double maxSum;            ///< The scaling region ends before the correlation sum reaches this.
    size_t slopeHalfWidth;    ///< A local slope is fitted over this many bins on either side.
    size_t plateauBins;       ///< The scaling region spans this many bins.
    double minSlope;          ///< A region whose mean slope is below this is a flat stretch of the sum, not a scaling region.
    double steadyFraction;    ///< The region at the smallest distances whose slopes vary by no more than this fraction of their mean is taken.
    double looseFraction;     ///< If there is none, the steadiest region whose slopes vary by no more than this fraction of their mean is taken.
};

/// @brief The dimension found for vectors of one dimension.
struct DimensionAtEmbedding {
    size_t embeddingDimension;  ///< The dimension of the vectors.
    bool found;                 ///< Whether a scaling region was found.
    double dimension;           ///< The mean local slope of ln C against ln r in the scaling region.
    double spread;              ///< The standard deviation of the local slope in the scaling region.
    double radiusLow;           ///< The distance at which the scaling region starts, in standard deviations of the signal.
    double radiusHigh;          ///< The distance at which it ends.
    double sumLow;              ///< The correlation sum where it starts.
    double sumHigh;             ///< The correlation sum where it ends.
};

/**
 * @param sums The counts.
 * @param settings How to find the scaling region.
 * @return For every dimension of the vectors from 1 to the largest, the correlation dimension of its scaling region.
 */
std::vector<DimensionAtEmbedding> correlationDimensions(const CorrelationSums& sums, const ScalingSettings& settings);

/// @brief What the dimensions found for the various embedding dimensions add up to.
struct DimensionVerdict {
    bool saturated;               ///< Whether the dimension stops growing as the vectors grow.
    size_t embeddingDimension;    ///< The smallest dimension of the vectors from which it has stopped.
    double dimension;             ///< The dimension of the attractor; meaningful only if `saturated`.
    double spread;                ///< Half the range of the values it was taken over.
};

/**
 * @brief Decides whether the dimension has saturated.
 * @param byEmbedding The dimensions found.
 * @param tolerance Three dimensions of the vectors in a row whose values differ by no more than `tolerance`, or ten percent of
 *        their mean if that is more, count as saturated.
 * @return The verdict.
 */
DimensionVerdict saturation(const std::vector<DimensionAtEmbedding>& byEmbedding, double tolerance);

/**
 * @param independentPoints The number of independent points the record holds: its length in decorrelation times.
 * @return The largest dimension a record of that many points can show, 2 log10 N (Eckmann and Ruelle, 1992).
 */
double ruelleLimit(double independentPoints);

}  // namespace series

#endif //CUDABANDED_SERIES_CORRELATIONDIMENSION_H
