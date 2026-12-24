#pragma once

#include <cmath>
#include <vector>

namespace series {

/// @brief The sums over a range of points that a least squares line needs.
struct LineSums {
    double n = 0;   ///< The number of points.
    double x = 0;   ///< The sum of x.
    double y = 0;   ///< The sum of y.
    double xx = 0;  ///< The sum of x squared.
    double xy = 0;  ///< The sum of x times y.
};

/// @brief Adds the point (x, y) to the sums, without counting it.
inline void addPoint(LineSums& sums, double x, double y) {
    sums.x += x;
    sums.y += y;
    sums.xx += x * x;
    sums.xy += x * y;
}

/// @return The sums over the points [first, last] of x and y.
inline LineSums sumsOver(const std::vector<double>& x, const std::vector<double>& y, size_t first, size_t last) {
    LineSums sums;
    sums.n = static_cast<double>(last - first + 1);
    for (size_t k = first; k <= last; ++k) addPoint(sums, x[k], y[k]);
    return sums;
}

/// @return The slope of the least squares line through the points that gave `sums`.
inline double slopeOf(const LineSums& sums) { return (sums.n * sums.xy - sums.x * sums.y) / (sums.n * sums.xx - sums.x * sums.x); }

/// @return The intercept of the least squares line through the points that gave `sums`, given its slope.
inline double interceptOf(const LineSums& sums, double slope) { return (sums.y - slope * sums.x) / sums.n; }

/// @return The slope of the least squares line through the points [first, last] of x and y.
inline double slopeOver(const std::vector<double>& x, const std::vector<double>& y, size_t first, size_t last) {
    return slopeOf(sumsOver(x, y, first, last));
}

/// @return The sum of the squared distances above or below the line, over the points [first, last].
inline double residualSquares(const std::vector<double>& x, const std::vector<double>& y, size_t first, size_t last, double slope, double intercept) {
    double total = 0;
    for (size_t k = first; k <= last; ++k) total += (y[k] - intercept - slope * x[k]) * (y[k] - intercept - slope * x[k]);
    return total;
}

/// @return The standard error of the slope, given the sums and the sum of squared residuals; 0 for fewer than three points.
inline double slopeError(const LineSums& sums, double residuals) {
    const double spreadOfX = sums.xx - sums.x * sums.x / sums.n;
    return sums.n > 2 ? std::sqrt(residuals / (sums.n - 2) / spreadOfX) : 0.0;
}

}  // namespace series
