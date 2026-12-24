#pragma once

#include <cmath>
#include <vector>

namespace series {

/// @brief The mean and the standard deviation of a signal.
struct Moments {
    double mean;       ///< The mean.
    double deviation;  ///< The standard deviation, dividing by the number of samples.
};

/// @return The mean of the `count` samples of x that start at index `first`, taken `stride` rows apart.
inline double meanOfStrided(const std::vector<double>& x, size_t first, size_t stride, size_t count) {
    double sum = 0;
    for (size_t k = 0; k < count; ++k) sum += x[first + k * stride];
    return sum / static_cast<double>(count);
}

/// @return The standard deviation about `mean` of the `count` samples of x that start at index `first`, taken `stride` rows apart.
inline double deviationOfStrided(const std::vector<double>& x, size_t first, size_t stride, size_t count, double mean) {
    double squares = 0;
    for (size_t k = 0; k < count; ++k) squares += (x[first + k * stride] - mean) * (x[first + k * stride] - mean);
    return std::sqrt(squares / static_cast<double>(count));
}

/// @return The mean and the standard deviation of the `count` samples of x that start at index `first`, taken `stride` rows apart.
inline Moments momentsOfStrided(const std::vector<double>& x, size_t first, size_t stride, size_t count) {
    const double mean = meanOfStrided(x, first, stride, count);
    return {mean, deviationOfStrided(x, first, stride, count, mean)};
}

/// @return The mean and the standard deviation of the `count` samples of x that start at index `first`, one after the other.
inline Moments momentsOfRange(const std::vector<double>& x, size_t first, size_t count) { return momentsOfStrided(x, first, 1, count); }

/// @return The mean and the standard deviation of `x`.
inline Moments momentsOf(const std::vector<double>& x) { return momentsOfRange(x, 0, x.size()); }

}  // namespace series
