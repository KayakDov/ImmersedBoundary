/**
 * @file RandomField.h
 * @ingroup cfd_solver
 * @brief The values that a field starts from when its starting value is a RandomStart: one value for each cell, drawn on the host before anything goes to a GPU.
 *
 * The values are drawn from a Mersenne twister (std::mt19937_64) that a seed and a stream number start. The standard fixes both the engine and the way a seed is expanded into its
 * state, so the sequence of integers is the same on every computer. The conversion from integers to uniform and gaussian values is written out here, because the standard leaves
 * the distributions of the library to the implementation. A different compiler, math library or setting for fused multiply-add can still change the last digits of a value.
 */

#ifndef CFDSOLVER_RANDOMFIELD_H
#define CFDSOLVER_RANDOMFIELD_H

#include <cstddef>
#include <vector>

#include "../config/RandomStart.h"

namespace random_field {

/**
 * @brief Draws `count` values, each independent of the others, from the distribution of a random start.
 * @tparam Real The precision of the run, which each value is rounded to.
 * @param start The distribution that every value is drawn from.
 * @param seed The seed of the run, a whole number of at least 0.
 * @param stream Which stream of the seed to draw from, a whole number of at least 0: values that are drawn from different streams, or seeds, do not follow one another.
 * @param count How many values.
 * @return The values, in the order that the cells of a field are numbered.
 */
template<typename Real>
std::vector<Real> draw(const RandomStart& start, int seed, int stream, size_t count);

/**
 * @param start A distribution.
 * @return The largest magnitude that a value drawn from it can have, before it is rounded to the precision of the run: for a uniform start the larger of the magnitudes of its
 * two ends, and for a gaussian start the mean's magnitude and nine standard deviations more, which no value that this generator draws reaches.
 */
double largestMagnitudeThatCanBeDrawn(const RandomStart& start);

} // namespace random_field

#endif //CFDSOLVER_RANDOMFIELD_H
