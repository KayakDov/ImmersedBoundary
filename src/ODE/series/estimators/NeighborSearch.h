#ifndef CUDABANDED_SERIES_NEIGHBORSEARCH_H
#define CUDABANDED_SERIES_NEIGHBORSEARCH_H

/**
 * @file NeighborSearch.h
 * @brief The nearest neighbour of a delay vector among the others, outside its Theiler window.
 */

#include <cstddef>
#include <limits>

#include "../embedding/DelayEmbedding.h"

namespace series {

/**
 * @param a The first coordinate of one vector.
 * @param b The first coordinate of another.
 * @param delay The distance in the signal between the coordinates of a vector.
 * @param dimension The number of coordinates.
 * @param limit A squared distance beyond which the exact value does not matter.
 * @return The squared distance between the vectors, or a value not less than `limit` as soon as it is known to reach it.
 */
inline float squaredDistance(const float* a, const float* b, size_t delay, size_t dimension, float limit) {
    float d2 = 0;
    for (size_t m = 0; m < dimension && d2 < limit; ++m) {
        const float d = a[m * delay] - b[m * delay];
        d2 += d * d;
    }
    return d2;
}

/**
 * @brief Looks for a vector nearer to vector i than the best so far among those from `first` up to but not including `last`.
 * @param bestD2 The squared distance of the best so far; lowered if a nearer one is found.
 * @param best The index of the best so far; updated if a nearer one is found.
 */
inline void nearerInRange(const DelayEmbedding& e, size_t dimension, size_t i, size_t first, size_t last, float& bestD2, size_t& best) {
    const float* a = e.z.data() + i;
    for (size_t j = first; j < last; ++j) {
        const float d2 = squaredDistance(a, e.z.data() + j, e.delay, dimension, bestD2);
        if (d2 < bestD2) { bestD2 = d2; best = j; }
    }
}

/**
 * @param e The embedding.
 * @param dimension The dimension of the vectors.
 * @param i The vector whose neighbour is wanted.
 * @param count Only vectors with an index below this are candidates.
 * @param nearestD2 Receives the squared distance to the neighbour.
 * @return The index of the nearest vector that is more than the Theiler window away in the signal, or `count` if there is none.
 */
inline size_t nearestNeighbour(const DelayEmbedding& e, size_t dimension, size_t i, size_t count, float& nearestD2) {
    nearestD2 = std::numeric_limits<float>::max();
    size_t best = count;
    if (i > e.theiler) nearerInRange(e, dimension, i, 0, i - e.theiler, nearestD2, best);
    if (i + e.theiler + 1 < count) nearerInRange(e, dimension, i, i + e.theiler + 1, count, nearestD2, best);
    return best;
}

}  // namespace series

#endif //CUDABANDED_SERIES_NEIGHBORSEARCH_H
