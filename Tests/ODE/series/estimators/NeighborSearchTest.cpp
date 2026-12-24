/**
 * @file NeighborSearchTest.cpp
 * @brief GoogleTest verification of the search for the nearest delay vector outside the Theiler window, against a search that tries every
 * pair. Host only; no GPU is needed.
 */

#include <gtest/gtest.h>

#include <limits>
#include <random>

#include "ODE/series/estimators/NeighborSearch.h"
#include "common/TestEmbeddings.h"

using namespace series;
using test_signals::embeddingOfSamples;

namespace {

/// @return An embedding of random numbers, with `dimension` coordinates a vector, `delay` apart.
DelayEmbedding randomEmbedding(size_t n, size_t dimension, size_t delay, size_t theiler, unsigned seed) {
    std::mt19937 engine(seed);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::vector<float> z(n);
    for (float& v : z) v = uniform(engine);
    return embeddingOfSamples(std::move(z), dimension, delay, theiler);
}

/// @brief The nearest neighbour of vector i found by trying every vector.
size_t bruteForce(const DelayEmbedding& e, size_t dimension, size_t i, size_t count, float& d2Out) {
    d2Out = std::numeric_limits<float>::max();
    size_t best = count;
    for (size_t j = 0; j < count; ++j) {
        if ((i > j ? i - j : j - i) <= e.theiler) continue;
        float d2 = 0;
        for (size_t m = 0; m < dimension; ++m) d2 += (e.z[i + m * e.delay] - e.z[j + m * e.delay]) * (e.z[i + m * e.delay] - e.z[j + m * e.delay]);
        if (d2 < d2Out) { d2Out = d2; best = j; }
    }
    return best;
}

}  // namespace

/// The squared distance stops being added up once it reaches the limit, but is exact below it.
TEST(NeighborSearchTest, TheSquaredDistanceIsExactBelowTheLimitAndNotBelowItAbove) {
    const float a[] = {0, 3, 0, 0}, b[] = {0, 0, 0, 4};
    EXPECT_FLOAT_EQ(squaredDistance(a, b, 1, 4, 1e9f), 25.0f);
    EXPECT_GE(squaredDistance(a, b, 1, 4, 5.0f), 5.0f);
}

/// The nearest neighbour is the one that trying every vector finds, for several dimensions, delays and Theiler windows.
TEST(NeighborSearchTest, FindsTheNearestNeighbourThatTryingEveryVectorFinds) {
    for (size_t dimension : {1u, 2u, 4u}) {
        for (size_t theiler : {0u, 3u, 20u}) {
            const DelayEmbedding e = randomEmbedding(400, 4, 3, theiler, 5);
            const size_t count = e.z.size() - 3 * 3;
            for (size_t i = 0; i < count; i += 17) {
                float want = 0, got = 0;
                const size_t expected = bruteForce(e, dimension, i, count, want);
                EXPECT_EQ(nearestNeighbour(e, dimension, i, count, got), expected) << "i " << i << " dimension " << dimension << " theiler " << theiler;
                EXPECT_FLOAT_EQ(got, want);
            }
        }
    }
}

/// With a Theiler window as wide as the signal there is no neighbour: the answer is `count`.
TEST(NeighborSearchTest, AWindowAsWideAsTheSignalLeavesNoNeighbour) {
    const DelayEmbedding e = randomEmbedding(50, 2, 1, 100, 6);
    float d2 = 0;
    EXPECT_EQ(nearestNeighbour(e, 2, 10, 49, d2), 49u);
}

/// Only the first `count` vectors are candidates.
TEST(NeighborSearchTest, OnlyTheFirstCountVectorsAreCandidates) {
    const DelayEmbedding e = randomEmbedding(300, 2, 1, 2, 7);
    float d2 = 0;
    for (size_t i = 0; i < 100; i += 9) EXPECT_LT(nearestNeighbour(e, 2, i, 100, d2), 100u);
}
