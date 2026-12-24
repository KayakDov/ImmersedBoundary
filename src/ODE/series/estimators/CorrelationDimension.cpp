#include "CorrelationDimension.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "../util/LeastSquares.h"
#include "../util/Moments.h"
#include "../util/ParallelFor.h"

namespace series {

namespace {

constexpr std::uint32_t kLowestBits = static_cast<std::uint32_t>(127 + kLowestExponent) << 23;  ///< The bit pattern of 2^kLowestExponent.
constexpr std::uint32_t kBaseBin = kLowestBits >> 20;                                           ///< The exponent and three mantissa bits of it.

/// @return The bin of the squared distance `d2`, which is below 4: those below the lowest bin go in bin 0.
inline size_t binOf(float d2) {
    std::uint32_t bits;
    std::memcpy(&bits, &d2, sizeof bits);
    return bits < kLowestBits ? 0 : static_cast<size_t>((bits >> 20) - kBaseBin);
}

/// @return The square of the difference of a and b.
inline float squaredDifference(float a, float b) { return (a - b) * (a - b); }

/// @brief Counts one pair, in each dimension until the distance passes the cap.
inline void countPair(const float* a, const float* b, size_t delay, size_t dimensions, float cap, std::uint64_t* histogram) {
    float d2 = 0;
    for (size_t m = 0; m < dimensions; ++m) {
        d2 += squaredDifference(a[m * delay], b[m * delay]);
        if (d2 >= cap) return;
        ++histogram[m * kBins + binOf(d2)];
    }
}

/// @brief Pairs vector `i` with the vectors from `first` up to but not including `last`.
void countRange(const DelayEmbedding& e, size_t i, size_t first, size_t last, float cap, std::uint64_t* histogram) {
    const float* a = e.z.data() + i;
    for (size_t j = first; j < last; ++j) countPair(a, e.z.data() + j, e.delay, e.maxDimension, cap, histogram);
}

/// @brief Pairs vector `i` with every vector that is more than the Theiler window before it, and counts the pairs.
void countBefore(const DelayEmbedding& e, size_t i, float cap, CorrelationSums& into) {
    if (i <= e.theiler) return;
    countRange(e, i, 0, i - e.theiler, cap, into.counts.data());
    into.pairs += i - e.theiler;
}

/// @brief Pairs vector `i` with every vector that is more than the Theiler window after it, and counts the pairs.
void countAfter(const DelayEmbedding& e, size_t i, float cap, CorrelationSums& into) {
    const size_t first = i + e.theiler + 1;
    if (first >= e.vectors()) return;
    countRange(e, i, first, e.vectors(), cap, into.counts.data());
    into.pairs += e.vectors() - first;
}

/// @brief Pairs vector `i` with every vector that is more than the Theiler window away from it; adds the number of pairs to `into`.
void countAround(const DelayEmbedding& e, size_t i, float cap, CorrelationSums& into) {
    countBefore(e, i, cap, into);
    countAfter(e, i, cap, into);
}

/// @return The ln of the distance at the upper edge of bin b.
double lnRadiusOf(size_t b) { return std::log(binUpperRadius(b)); }

/// @return The ln of the fraction of pairs that are within; a very negative number if none are.
double lnFraction(std::uint64_t within, std::uint64_t pairs) {
    return within ? std::log(static_cast<double>(within) / static_cast<double>(pairs)) : -1e300;
}

/// @brief The correlation sum of one dimension of the vectors, as arrays over the bins.
struct SumCurve {
    std::vector<double> lnRadius;
    std::vector<double> lnSum;
    std::vector<std::uint64_t> pairsWithin;
};

/// @return A curve with a zero in each of its bins.
SumCurve emptyCurve() { return {std::vector<double>(kBins), std::vector<double>(kBins), std::vector<std::uint64_t>(kBins)}; }

/// @brief Sets bin b of the curve, given the number of pairs within its upper edge and the number of all pairs.
void fillBin(SumCurve& curve, std::uint64_t pairs, size_t b, std::uint64_t within) {
    curve.pairsWithin[b] = within;
    curve.lnRadius[b] = lnRadiusOf(b);
    curve.lnSum[b] = lnFraction(within, pairs);
}

/// @return The correlation sum for dimension m.
SumCurve sumCurve(const CorrelationSums& sums, size_t m) {
    SumCurve curve = emptyCurve();
    std::uint64_t within = 0;
    for (size_t b = 0; b < kBins; ++b) fillBin(curve, sums.pairs, b, within += sums.counts[(m - 1) * kBins + b]);
    return curve;
}

/// @brief The local slopes of a correlation sum, and which of them rest on enough pairs and a small enough sum.
struct LocalSlopes {
    std::vector<double> slope;
    std::vector<char> usable;
};

/// @return Whether the slope around bin b rests on enough pairs and a small enough sum.
bool isUsable(const SumCurve& curve, size_t b, const ScalingSettings& settings) {
    const size_t h = settings.slopeHalfWidth;
    return curve.pairsWithin[b - h] >= settings.minPairs && curve.lnSum[b + h] <= std::log(settings.maxSum);
}

/// @brief Sets the slope at bin b, fitted over the bins around it, if it is usable.
void setSlope(LocalSlopes& out, const SumCurve& curve, size_t b, const ScalingSettings& settings) {
    const size_t h = settings.slopeHalfWidth;
    out.usable[b] = isUsable(curve, b, settings);
    if (out.usable[b]) out.slope[b] = slopeOver(curve.lnRadius, curve.lnSum, b - h, b + h);
}

/// @return The slope at each bin, fitted over the bins around it.
LocalSlopes localSlopes(const SumCurve& curve, const ScalingSettings& settings) {
    const size_t h = settings.slopeHalfWidth;
    LocalSlopes out{std::vector<double>(kBins, 0.0), std::vector<char>(kBins, 0)};
    for (size_t b = h; b + h < kBins; ++b) setSlope(out, curve, b, settings);
    return out;
}

/// @return Whether the bins [first, first + count) all have usable slopes.
bool allUsable(const LocalSlopes& slopes, size_t first, size_t count) {
    for (size_t k = first; k < first + count; ++k) if (!slopes.usable[k]) return false;
    return true;
}

/// @return Whether the run of `count` bins from `first` is usable, has a mean slope of at least the floor, and varies by no more than the steady fraction of it.
bool isSteadyRun(const LocalSlopes& slopes, size_t first, size_t count, const ScalingSettings& settings) {
    if (!allUsable(slopes, first, count)) return false;
    const Moments slopeMoments = momentsOfRange(slopes.slope, first, count);
    return slopeMoments.mean >= settings.minSlope && slopeMoments.deviation <= settings.steadyFraction * slopeMoments.mean;
}

/// @return The first bin of the smallest-distance run of `count` usable bins whose mean slope is at least the floor and whose slopes
/// vary by no more than the steady fraction of it, or kBins if there is none.
size_t firstSteadyRun(const LocalSlopes& slopes, size_t count, const ScalingSettings& settings) {
    for (size_t first = 0; first + count <= kBins; ++first) if (isSteadyRun(slopes, first, count, settings)) return first;
    return kBins;
}

/// @return The variation of the slopes of a run as a fraction of their mean; the largest double if the run is unusable or its mean is below the floor.
double variationOf(const LocalSlopes& slopes, size_t first, size_t count, const ScalingSettings& settings) {
    const double unusable = std::numeric_limits<double>::max();
    if (!allUsable(slopes, first, count)) return unusable;
    const Moments slopeMoments = momentsOfRange(slopes.slope, first, count);
    return slopeMoments.mean >= settings.minSlope ? slopeMoments.deviation / slopeMoments.mean : unusable;
}

/// @brief The flattest run found so far, and its variation as a fraction of its mean slope.
struct Flattest {
    size_t first;
    double fraction;
};

/// @brief Replaces `best` with the run at `first` if its variation is no greater.
void keepIfFlatter(Flattest& best, size_t first, double fraction) {
    if (fraction <= best.fraction) best = {first, fraction};
}

/// @return The first bin of the run of `count` usable bins whose slopes vary least, as a fraction of their mean, among those whose mean
/// slope is at least the floor and whose variation is at most the loose fraction; kBins if there is none.
size_t flattestRun(const LocalSlopes& slopes, size_t count, const ScalingSettings& settings) {
    Flattest best{kBins, settings.looseFraction};
    for (size_t first = 0; first + count <= kBins; ++first) keepIfFlatter(best, first, variationOf(slopes, first, count, settings));
    return best.first;
}

/// @return The first bin of the scaling region: the one at the smallest distances that is steady, or else the steadiest there is.
size_t scalingStart(const LocalSlopes& slopes, const ScalingSettings& settings) {
    const size_t steady = firstSteadyRun(slopes, settings.plateauBins, settings);
    return steady != kBins ? steady : flattestRun(slopes, settings.plateauBins, settings);
}

/// @return The dimension found in the scaling region that starts at bin `first`.
DimensionAtEmbedding foundRegion(const SumCurve& curve, const LocalSlopes& slopes, size_t m, size_t first, const ScalingSettings& settings) {
    const Moments slopeMoments = momentsOfRange(slopes.slope, first, settings.plateauBins);
    const size_t last = first + settings.plateauBins - 1;
    return {m, true, slopeMoments.mean, slopeMoments.deviation, std::exp(curve.lnRadius[first]), std::exp(curve.lnRadius[last]), std::exp(curve.lnSum[first]), std::exp(curve.lnSum[last])};
}

/// @return The dimension found in one correlation sum.
DimensionAtEmbedding scalingRegion(const CorrelationSums& sums, size_t m, const ScalingSettings& settings) {
    const SumCurve curve = sumCurve(sums, m);
    const LocalSlopes slopes = localSlopes(curve, settings);
    const size_t first = scalingStart(slopes, settings);
    if (first == kBins) return {m, false, 0, 0, 0, 0, 0, 0};
    return foundRegion(curve, slopes, m, first, settings);
}

/// @return The square of the largest distance counted, at most 2, as the cap on the squared distance.
float squaredCap(double maxRadius) { return static_cast<float>(std::min(maxRadius, 2.0) * std::min(maxRadius, 2.0)); }

/// @brief Counts the pairs of the references from number `first` up to but not including `last`.
void countReferences(const DelayEmbedding& e, size_t references, size_t first, size_t last, float cap, CorrelationSums& into) {
    const size_t n = e.vectors();
    for (size_t r = first; r < last; ++r) countAround(e, r * n / references, cap, into);
}

/// @return The sums of all threads, added into the first.
CorrelationSums merged(std::vector<CorrelationSums>& perThread) {
    for (size_t w = 1; w < perThread.size(); ++w) perThread[0].add(perThread[w]);
    return perThread[0];
}

/// @return Whether the three dimensions from index `first` were all found.
bool allFound(const std::vector<DimensionAtEmbedding>& byEmbedding, size_t first, size_t count) {
    for (size_t k = first; k < first + count; ++k) if (!byEmbedding[k].found) return false;
    return true;
}

/// @brief The lowest, the highest and the mean of three dimensions.
struct Spread {
    double low;
    double high;
    double mean;
};

/// @return The spread of the dimensions at the three embeddings from index `first`.
Spread spreadOfThree(const std::vector<DimensionAtEmbedding>& byEmbedding, size_t first) {
    const double a = byEmbedding[first].dimension, b = byEmbedding[first + 1].dimension, c = byEmbedding[first + 2].dimension;
    return {std::min({a, b, c}), std::max({a, b, c}), (a + b + c) / 3};
}

/// @return How far dimensions with the given mean may differ and still agree.
double allowedSpread(double tolerance, double mean) { return std::max(tolerance, 0.1 * mean); }

/// @brief The run of agreeing dimensions: its highest, its lowest, the sum of its dimensions and how many there are.
struct AgreeingRun {
    double top;
    double bottom;
    double sum;
    size_t count;
};

/// @brief Adds the dimension d to the run.
void extend(AgreeingRun& run, double d) {
    run.top = std::max(run.top, d);
    run.bottom = std::min(run.bottom, d);
    run.sum += d;
    ++run.count;
}

/// @return Whether the three dimensions from index `first` were found and agree; sets `spread` to theirs.
bool agreeAt(const std::vector<DimensionAtEmbedding>& byEmbedding, size_t first, double tolerance, Spread& spread) {
    if (!allFound(byEmbedding, first, 3)) return false;
    spread = spreadOfThree(byEmbedding, first);
    return spread.high - spread.low <= allowedSpread(tolerance, spread.mean);
}

/// @return Whether the dimension at index k was found and is within the allowed spread of the mean.
bool closeToMean(const DimensionAtEmbedding& d, const Spread& spread, double tolerance) {
    return d.found && std::fabs(d.dimension - spread.mean) <= allowedSpread(tolerance, spread.mean);
}

/// @return The verdict for the agreeing run that starts at index `first`, which holds at least three embeddings.
DimensionVerdict verdictFrom(const std::vector<DimensionAtEmbedding>& byEmbedding, size_t first, const Spread& spread, double tolerance) {
    AgreeingRun run{spread.high, spread.low, 0, 0};
    for (size_t k = first; k < byEmbedding.size() && closeToMean(byEmbedding[k], spread, tolerance); ++k) extend(run, byEmbedding[k].dimension);
    return {true, first + 1, run.sum / static_cast<double>(run.count), (run.top - run.bottom) / 2};
}

}  // namespace

double binUpperRadius(size_t b) {
    const double octaveStart = std::ldexp(1.0, kLowestExponent + static_cast<int>(b / kSubBinsPerOctave));
    const double edge = octaveStart * (1.0 + static_cast<double>(b % kSubBinsPerOctave + 1) / kSubBinsPerOctave);
    return std::sqrt(edge);
}

void CorrelationSums::add(const CorrelationSums& other) {
    pairs += other.pairs;
    for (size_t k = 0; k < counts.size(); ++k) counts[k] += other.counts[k];
}

CorrelationSums countPairs(const DelayEmbedding& e, size_t references, double maxRadius, size_t threads) {
    const float cap = squaredCap(maxRadius);
    std::vector<CorrelationSums> perThread(threads, CorrelationSums(e.maxDimension));
    parallelChunks(references, 8, threads, [&](size_t first, size_t last, size_t worker) { countReferences(e, references, first, last, cap, perThread[worker]); });
    return merged(perThread);
}

std::vector<DimensionAtEmbedding> correlationDimensions(const CorrelationSums& sums, const ScalingSettings& settings) {
    std::vector<DimensionAtEmbedding> found;
    for (size_t m = 1; m <= sums.maxDimension; ++m) found.push_back(scalingRegion(sums, m, settings));
    return found;
}

DimensionVerdict saturation(const std::vector<DimensionAtEmbedding>& byEmbedding, double tolerance) {
    Spread spread{};
    for (size_t m = 2; m + 2 <= byEmbedding.size(); ++m)
        if (agreeAt(byEmbedding, m - 1, tolerance, spread)) return verdictFrom(byEmbedding, m - 1, spread, tolerance);
    return {false, 0, 0, 0};
}

double ruelleLimit(double independentPoints) { return 2 * std::log10(std::max(independentPoints, 1.0)); }

}  // namespace series
