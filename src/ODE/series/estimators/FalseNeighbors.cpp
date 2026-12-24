#include "FalseNeighbors.h"

#include <cmath>

#include "NeighborSearch.h"
#include "../util/ParallelFor.h"

namespace series {

namespace {

/// @brief How many references were tested, and how many of those had a false nearest neighbour.
struct Tally {
    size_t wrong = 0;
    size_t tested = 0;
};

/// @return The distance in the coordinate that dimension m adds, between vectors i and j.
double extraDistance(const DelayEmbedding& e, size_t m, size_t i, size_t j) {
    return std::fabs(static_cast<double>(e.z[i + m * e.delay]) - static_cast<double>(e.z[j + m * e.delay]));
}

/// @return Whether the nearest neighbour j of vector i in dimension m, found at squared distance d2, is false.
bool isFalse(const DelayEmbedding& e, size_t m, size_t i, size_t j, float d2, const FalseNeighborRule& rule) {
    if (d2 <= 0) return false;
    const double extra = extraDistance(e, m, i, j);
    const double distance = std::sqrt(static_cast<double>(d2));
    return extra / distance > rule.ratio || std::sqrt(distance * distance + extra * extra) > rule.size;
}

/// @brief Counts one tested reference, and whether its neighbour was false.
void record(Tally& into, bool wasFalse) {
    ++into.tested;
    if (wasFalse) ++into.wrong;
}

/// @brief Tests the nearest neighbour of vector i in dimension m, if it has one.
void testReference(const DelayEmbedding& e, size_t m, size_t i, const FalseNeighborRule& rule, Tally& into) {
    float d2 = 0;
    const size_t j = nearestNeighbour(e, m, i, e.vectors(), d2);
    if (j >= e.vectors()) return;
    record(into, isFalse(e, m, i, j, d2, rule));
}

/// @brief Tests the references from number `first` up to but not including `last`.
void testChunk(const DelayEmbedding& e, size_t m, size_t references, size_t first, size_t last, const FalseNeighborRule& rule, Tally& into) {
    for (size_t r = first; r < last; ++r) testReference(e, m, r * e.vectors() / references, rule, into);
}

/// @return The tallies of all threads, added.
Tally sumOf(const std::vector<Tally>& tallies) {
    Tally total;
    for (const Tally& t : tallies) { total.wrong += t.wrong; total.tested += t.tested; }
    return total;
}

/// @return How many of the references have a false nearest neighbour in dimension m, among those that have a neighbour at all.
Tally countFalse(const DelayEmbedding& e, size_t m, size_t references, const FalseNeighborRule& rule, size_t threads) {
    std::vector<Tally> tallies(threads);
    parallelChunks(references, 8, threads, [&](size_t first, size_t last, size_t worker) { testChunk(e, m, references, first, last, rule, tallies[worker]); });
    return sumOf(tallies);
}

/// @return The fraction of the tested references whose neighbour was false; 1 if none could be tested.
double fractionOf(const Tally& tally) {
    return tally.tested ? static_cast<double>(tally.wrong) / static_cast<double>(tally.tested) : 1.0;
}

}  // namespace

std::vector<double> falseNeighborFractions(const DelayEmbedding& e, size_t references, const FalseNeighborRule& rule, size_t threads) {
    std::vector<double> fractions;
    for (size_t m = 1; m < e.maxDimension; ++m) fractions.push_back(fractionOf(countFalse(e, m, references, rule, threads)));
    return fractions;
}

size_t embeddingDimensionFrom(const std::vector<double>& fractions, double threshold) {
    for (size_t m = 1; m < fractions.size(); ++m)
        if (fractions[m - 1] <= threshold && fractions[m] <= threshold) return m;
    return 0;
}

}  // namespace series
