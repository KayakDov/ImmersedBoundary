#include "DivergenceRate.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "../util/LeastSquares.h"
#include "NeighborSearch.h"
#include "../util/ParallelFor.h"

namespace series {

namespace {

/// @brief The sum of ln distance after each step, and how many references contributed to it, for one thread.
struct Accumulator {
    std::vector<double> sumLn;
    std::vector<size_t> count;
    /// @param steps How many samples the pairs are followed; the sums hold one more than this.
    explicit Accumulator(size_t steps) : sumLn(steps + 1, 0.0), count(steps + 1, 0) {}
};

/// @brief What every reference of one divergence curve shares.
struct Job {
    const DelayEmbedding& e;  ///< The vectors.
    size_t dimension;         ///< The number of delay coordinates used.
    size_t references;        ///< The number of reference vectors.
    size_t count;             ///< The number of vectors that may be a reference or a neighbour.
    size_t steps;             ///< How many samples each pair is followed.
};

/// @return The distance between the vectors at a and b.
double distanceBetween(const float* a, const float* b, size_t delay, size_t dimension) {
    return std::sqrt(static_cast<double>(squaredDistance(a, b, delay, dimension, std::numeric_limits<float>::max())));
}

/// @brief Adds ln of the distance d to step k of `into`; a zero distance is skipped.
void addDistance(Accumulator& into, size_t k, double d) {
    if (d <= 0) return;
    into.sumLn[k] += std::log(d);
    ++into.count[k];
}

/// @brief Follows the pair (i, j) for `steps` samples and adds ln of their distance at each to `into`.
void followPair(const DelayEmbedding& e, size_t dimension, size_t i, size_t j, size_t steps, Accumulator& into) {
    for (size_t k = 0; k <= steps; ++k) addDistance(into, k, distanceBetween(e.z.data() + i + k, e.z.data() + j + k, e.delay, dimension));
}

/// @brief Finds the nearest neighbour of reference number r and follows the pair.
void followReference(const Job& job, size_t r, Accumulator& into) {
    float nearestD2 = 0;
    const size_t i = r * job.count / job.references;
    const size_t j = nearestNeighbour(job.e, job.dimension, i, job.count, nearestD2);
    if (j < job.count) followPair(job.e, job.dimension, i, j, job.steps, into);
}

/// @return The sum of ln distance and the number of pairs behind it at step k, over all threads.
std::pair<double, size_t> totalAt(const std::vector<Accumulator>& perThread, size_t k) {
    double sum = 0;
    size_t n = 0;
    for (const Accumulator& a : perThread) { sum += a.sumLn[k]; n += a.count[k]; }
    return {sum, n};
}

/// @brief Sets the time and the mean ln distance at step k of the curve.
void setMean(DivergenceCurve& curve, size_t k, double step, const std::vector<Accumulator>& perThread) {
    const std::pair<double, size_t> total = totalAt(perThread, k);
    curve.time[k] = step * static_cast<double>(k);
    curve.meanLn[k] = total.second ? total.first / static_cast<double>(total.second) : 0.0;
}

/// @return The curve of mean ln distance, from the sums of all threads.
DivergenceCurve averaged(const Job& job, const std::vector<Accumulator>& perThread) {
    DivergenceCurve curve{job.dimension, job.references, std::vector<double>(job.steps + 1), std::vector<double>(job.steps + 1)};
    for (size_t k = 0; k <= job.steps; ++k) setMean(curve, k, job.e.step, perThread);
    return curve;
}

/// @brief Follows the references from number `first` up to but not including `last`.
void followChunk(const Job& job, size_t first, size_t last, Accumulator& into) {
    for (size_t r = first; r < last; ++r) followReference(job, r, into);
}

/// @return The sums of ln distance that each of `threads` threads found, following all the references.
std::vector<Accumulator> followAll(const Job& job, size_t threads) {
    std::vector<Accumulator> perThread(threads, Accumulator(job.steps));
    parallelChunks(job.references, 8, threads, [&](size_t first, size_t last, size_t worker) { followChunk(job, first, last, perThread[worker]); });
    return perThread;
}

/// @return The least squares line through (x[k], y[k]) for k in [first, last], as {slope, standard error of the slope}.
std::pair<double, double> lineThrough(const std::vector<double>& x, const std::vector<double>& y, size_t first, size_t last) {
    const LineSums sums = sumsOver(x, y, first, last);
    const double slope = slopeOf(sums);
    const double residuals = residualSquares(x, y, first, last, slope, interceptOf(sums, slope));
    return {slope, slopeError(sums, residuals)};
}

/// @return The first index at which the curve has risen to `level`, or its size if it never does.
size_t firstAtOrAbove(const std::vector<double>& curve, double level) {
    for (size_t k = 0; k < curve.size(); ++k) if (curve[k] >= level) return k;
    return curve.size();
}

/// @return The rise of the curve: its highest mean ln distance less its first.
double riseOf(const DivergenceCurve& curve) { return *std::max_element(curve.meanLn.begin(), curve.meanLn.end()) - curve.meanLn.front(); }

/// @return A fit that says no straight stretch was found, for a curve that rose by `rise`.
DivergenceFit noFit(double rise) { return {false, 0, 0, 0, 0, rise}; }

/// @return The first index at which the curve has risen the given fraction of its rise.
size_t indexAtFraction(const DivergenceCurve& curve, double rise, double fraction) {
    return firstAtOrAbove(curve.meanLn, curve.meanLn.front() + fraction * rise);
}

/// @return Whether the window [first, last] is inside the curve and holds at least `minPoints` after the first.
bool windowFits(const DivergenceCurve& curve, size_t first, size_t last, size_t minPoints) {
    return last < curve.meanLn.size() && last >= first + minPoints;
}

}  // namespace

DivergenceCurve divergenceCurve(const DelayEmbedding& e, size_t dimension, size_t references, size_t steps, size_t threads) {
    const Job job{e, dimension, references, e.z.size() - (dimension - 1) * e.delay - steps, steps};
    return averaged(job, followAll(job, threads));
}

DivergenceFit fitDivergenceBetween(const DivergenceCurve& curve, size_t first, size_t last) {
    const double rise = riseOf(curve);
    if (last < first + 3 || last >= curve.meanLn.size()) return noFit(rise);
    const std::pair<double, double> line = lineThrough(curve.time, curve.meanLn, first, last);
    return {true, line.first, line.second, curve.time[first], curve.time[last], rise};
}

DivergenceFit fitDivergence(const DivergenceCurve& curve, const DivergenceFitSettings& settings) {
    const double rise = riseOf(curve);
    if (rise < settings.minRise) return noFit(rise);
    const size_t first = indexAtFraction(curve, rise, settings.riseFrom);
    const size_t last = indexAtFraction(curve, rise, settings.riseTo);
    return windowFits(curve, first, last, settings.minPoints) ? fitDivergenceBetween(curve, first, last) : noFit(rise);
}

}  // namespace series
