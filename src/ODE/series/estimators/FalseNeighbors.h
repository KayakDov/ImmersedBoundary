#ifndef CUDABANDED_SERIES_FALSENEIGHBORS_H
#define CUDABANDED_SERIES_FALSENEIGHBORS_H

/**
 * @file FalseNeighbors.h
 * @brief The smallest dimension of the delay vectors in which the orbit does not cross itself (Kennel, Brown and Abarbanel, 1992).
 */

#include <cstddef>
#include <vector>

#include "../embedding/DelayEmbedding.h"

namespace series {

/// @brief When a nearest neighbour counts as false.
struct FalseNeighborRule {
    double ratio;        ///< A neighbour is false if one more coordinate multiplies its distance by more than this.
    double size;         ///< Or if it ends up farther away than this many standard deviations of the signal.
};

/**
 * @brief The fraction of nearest neighbours that are false, for each dimension of the vectors.
 *
 * In dimension m, a vector and its nearest neighbour may be near only because the orbit is squashed into too few dimensions, so
 * that distant parts of it fall on top of each other. They give themselves away when the next coordinate is added: a true
 * neighbour stays near and a false one flies apart.
 *
 * @param e The embedding.
 * @param references How many vectors, spread evenly along the signal, to test.
 * @param rule When a neighbour counts as false.
 * @param threads How many threads work.
 * @return Element m - 1 is the fraction of false neighbours in dimension m, for m from 1 to one less than the largest dimension.
 */
std::vector<double> falseNeighborFractions(const DelayEmbedding& e, size_t references, const FalseNeighborRule& rule, size_t threads);

/**
 * @param fractions The fractions of false neighbours, by dimension.
 * @param threshold The fraction below which the neighbours count as all true.
 * @return The smallest dimension from which the fraction stays at or below `threshold` for that dimension and the next, or 0 if
 *         there is none.
 */
size_t embeddingDimensionFrom(const std::vector<double>& fractions, double threshold);

}  // namespace series

#endif //CUDABANDED_SERIES_FALSENEIGHBORS_H
