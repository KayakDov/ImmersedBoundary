/**
 * @file FalseNeighborsTest.cpp
 * @brief GoogleTest verification of the false nearest neighbour test for the dimension of the delay vectors. Host only; no GPU is needed.
 */

#include <gtest/gtest.h>

#include "ODE/series/estimators/FalseNeighbors.h"
#include "common/TestEmbeddings.h"
#include "common/TestSignals.h"

using namespace series;
using namespace test_signals;

namespace {

/// @return The fractions of false neighbours of a signal, with the delay 1.5 decorrelation times.
std::vector<double> fractionsOf(const RecordedSeries& s, size_t column) {
    return falseNeighborFractions(embeddingOf(s, column, 8, 40000), 2000, {10.0, 2.0}, 2);
}

}  // namespace

/// The embedding dimension is the first from which two in a row are at or below the threshold.
TEST(FalseNeighborsTest, TheDimensionIsWhereTheFractionFallsAndStays) {
    EXPECT_EQ(embeddingDimensionFrom({0.99, 0.4, 0.04, 0.02, 0.03}, 0.05), 3u);
    EXPECT_EQ(embeddingDimensionFrom({0.99, 0.4, 0.04, 0.2, 0.03, 0.01}, 0.05), 5u) << "a rise again restarts the search";
    EXPECT_EQ(embeddingDimensionFrom({0.99, 0.5, 0.4, 0.3}, 0.05), 0u);
    EXPECT_EQ(embeddingDimensionFrom({0.01}, 0.05), 0u) << "one value is not two in a row";
}

/// The Lorenz attractor needs three coordinates, and the neighbours are all true from there on.
TEST(FalseNeighborsTest, LorenzNeedsThreeOrFourCoordinates) {
    const std::vector<double> fractions = fractionsOf(sharedLorenz(), 1);
    EXPECT_GT(fractions[0], 0.9) << "in one dimension nearly every neighbour is false";
    const size_t m = embeddingDimensionFrom(fractions, 0.05);
    EXPECT_GE(m, 3u);
    EXPECT_LE(m, 4u);
}

/// A periodic signal is a closed curve, which two coordinates are enough to unfold.
TEST(FalseNeighborsTest, ASineNeedsTwoCoordinates) {
    const std::vector<double> fractions = fractionsOf(sineSeries(100000, 0.01, 7.123456789), 0);
    EXPECT_GT(fractions[0], fractions[1] + 0.05);
    EXPECT_EQ(embeddingDimensionFrom(fractions, 0.05), 2u);
}

/// Noise never unfolds: the neighbours stay false however many coordinates are added.
TEST(FalseNeighborsTest, NoiseNeverUnfolds) {
    EXPECT_EQ(embeddingDimensionFrom(fractionsOf(noiseSeries(100000, 0.01, 5), 0), 0.05), 0u);
}

/// The threads do not change what is found.
TEST(FalseNeighborsTest, TheThreadsDoNotChangeTheFractions) {
    const DelayEmbedding e = embeddingOf(sharedLorenz(), 0, 6, 20000);
    EXPECT_EQ(falseNeighborFractions(e, 1000, {10.0, 2.0}, 1), falseNeighborFractions(e, 1000, {10.0, 2.0}, 3));
}
