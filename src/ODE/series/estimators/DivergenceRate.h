#ifndef CUDABANDED_SERIES_DIVERGENCERATE_H
#define CUDABANDED_SERIES_DIVERGENCERATE_H

/**
 * @file DivergenceRate.h
 * @brief The largest Lyapunov exponent of the system behind a recorded signal, from how fast neighbouring orbits part
 *        (Rosenstein, Collins and De Luca, 1993; Kantz, 1994).
 */

#include <cstddef>
#include <vector>

#include "../embedding/DelayEmbedding.h"

namespace series {

/**
 * @brief The mean logarithm of the distance between two initially close points of the orbit, as time goes on.
 *
 * For each of a set of reference vectors, the nearest vector that is not within the Theiler window of it is found. Then both are
 * followed k samples along the signal, and ln of the distance between them is averaged over the references. While the pair is
 * small enough to part exponentially this curve is a straight line whose slope is the largest Lyapunov exponent.
 */
struct DivergenceCurve {
    size_t dimension;                 ///< The dimension of the vectors the neighbours were found in.
    size_t references;                ///< How many reference vectors were used.
    std::vector<double> time;         ///< time[k] is k samples, in the time of the file.
    std::vector<double> meanLn;       ///< meanLn[k] is the mean over the references of ln of the distance after k samples.
};

/**
 * @param e The embedding.
 * @param dimension The dimension of the vectors in which neighbours are found, at most `e.maxDimension`.
 * @param references How many reference vectors, spread evenly along the signal.
 * @param steps How many samples to follow the pairs for.
 * @param threads How many threads work.
 * @return The curve, from 0 to `steps` samples.
 */
DivergenceCurve divergenceCurve(const DelayEmbedding& e, size_t dimension, size_t references, size_t steps, size_t threads);

/// @brief How the straight part of the curve is chosen.
struct DivergenceFitSettings {
    double minRise;       ///< The curve must rise at least this much (in ln) for there to be a divergence at all.
    double riseFrom;      ///< The fit starts where the curve has risen this fraction of its total rise.
    double riseTo;        ///< The fit ends where it has risen this fraction.
    size_t minPoints;     ///< The fit needs at least this many samples.
};

/// @brief The largest Lyapunov exponent read off a divergence curve.
struct DivergenceFit {
    bool found;           ///< Whether the curve has a straight rising part.
    double rate;          ///< Its slope: the largest Lyapunov exponent, per unit of the time of the file.
    double error;         ///< The standard error of the slope, which is optimistic because neighbouring points of the curve are not independent.
    double fromTime;      ///< The fit covers times from here ...
    double toTime;        ///< ... to here.
    double rise;          ///< How much the curve rises in all, in ln.
};

/**
 * @param curve The divergence curve.
 * @param settings How to choose the straight part.
 * @return The fit; `found` is false when the curve does not rise (a regular signal, whose neighbouring orbits do not part
 *         exponentially) or has no straight part.
 */
DivergenceFit fitDivergence(const DivergenceCurve& curve, const DivergenceFitSettings& settings);

/**
 * @param curve The divergence curve.
 * @param first The first sample of the fit.
 * @param last The last sample of the fit; at least three after `first`.
 * @return The line through the curve from `first` to `last`; `found` is false if the range is too short.
 */
DivergenceFit fitDivergenceBetween(const DivergenceCurve& curve, size_t first, size_t last);

}  // namespace series

#endif //CUDABANDED_SERIES_DIVERGENCERATE_H
