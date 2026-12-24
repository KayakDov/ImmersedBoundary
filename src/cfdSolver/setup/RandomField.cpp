/**
 * @file RandomField.cpp
 * @ingroup cfd_solver
 * @brief Implementation of RandomField.h.
 */

#include "RandomField.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>

namespace random_field {

namespace {

/// @brief How many standard deviations from the mean no gaussian value reaches: the transform below gives at most the square root of -2 ln 2^-53, which is 8.6.
constexpr double kMostStandardDeviations = 9.0;

/// @brief 2^-53, the step between the values that a 53-bit integer makes in the interval from 0 to 1.
constexpr double kUnitStep = 1.0 / 9007199254740992.0;

/// @return The engine of the stream `stream` of `seed`.
std::mt19937_64 engineOf(int seed, int stream) {
    std::seed_seq sequence{(std::uint32_t)seed, (std::uint32_t)stream};
    return std::mt19937_64(sequence);
}

/// @return The next number of the engine as a value from 0, which it can be, up to 1, which it cannot.
double nextUnit(std::mt19937_64& engine) { return (double)(engine() >> 11) * kUnitStep; }

/// @return The next value of a gaussian distribution with mean 0 and standard deviation 1, by the Box-Muller transform of two uniform values.
double nextStandardGaussian(std::mt19937_64& engine) {
    const double radius = std::sqrt(-2.0 * std::log(1.0 - nextUnit(engine)));
    const double angle = 2.0 * std::acos(-1.0) * nextUnit(engine);
    return radius * std::cos(angle);
}

/// @return The next value of a uniform start, which the range of the start bounds.
double nextUniform(const RandomStart& start, std::mt19937_64& engine) {
    const double value = start.low() + nextUnit(engine) * (start.high() - start.low());
    return std::min(value, start.high());
}

/// @return The next value of a gaussian start.
double nextGaussian(const RandomStart& start, std::mt19937_64& engine) { return start.mean() + start.standardDeviation() * nextStandardGaussian(engine); }

/// @return The next value of the start.
double nextValue(const RandomStart& start, std::mt19937_64& engine) { return start.isUniform() ? nextUniform(start, engine) : nextGaussian(start, engine); }

} // namespace

template<typename Real>
std::vector<Real> draw(const RandomStart& start, int seed, int stream, size_t count) {
    std::mt19937_64 engine = engineOf(seed, stream);
    std::vector<Real> values(count);
    for (Real& value : values) value = (Real)nextValue(start, engine);
    return values;
}

double largestMagnitudeThatCanBeDrawn(const RandomStart& start) {
    if (start.isUniform()) return std::max(std::abs(start.low()), std::abs(start.high()));
    return std::abs(start.mean()) + kMostStandardDeviations * start.standardDeviation();
}

template std::vector<float> draw<float>(const RandomStart&, int, int, size_t);
template std::vector<double> draw<double>(const RandomStart&, int, int, size_t);

} // namespace random_field
