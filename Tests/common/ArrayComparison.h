#ifndef CUDABANDED_ARRAYCOMPARISON_H
#define CUDABANDED_ARRAYCOMPARISON_H

/**
 * @file ArrayComparison.h
 * @brief How the tests compare two numbers, or two arrays of numbers, that are meant to be the same to rounding.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace test_arrays {

/// @return Whether two numbers agree to `tolerance` of the larger magnitude; two zeros agree.
inline bool agree(double a, double b, double tolerance) { return std::fabs(a - b) <= tolerance * std::max(std::fabs(a), std::fabs(b)); }

/**
 * @param a One array.
 * @param b Another array of the same length.
 * @return The largest magnitude of any cell of either array.
 */
inline double largestMagnitude(const std::vector<double>& a, const std::vector<double>& b) {
    double largest = 0.0;
    for (size_t cell = 0; cell < a.size(); ++cell) largest = std::max({largest, std::fabs(a[cell]), std::fabs(b[cell])});
    return largest;
}

/**
 * @param a One array.
 * @param b Another array of the same length.
 * @param tolerance How far a cell may be from the other array's cell, as a fraction of the largest magnitude in either array.
 * @return How many cells differ by more than that. The measure is the arrays' own largest number and not each cell's, so that a cell which is nearly zero is not held to a
 * standard that rounding cannot meet, and an array of small numbers is not excused for being small.
 */
inline size_t cellsThatDiffer(const std::vector<double>& a, const std::vector<double>& b, double tolerance) {
    const double limit = tolerance * largestMagnitude(a, b);
    size_t differing = 0;
    for (size_t cell = 0; cell < a.size(); ++cell) differing += std::fabs(a[cell] - b[cell]) > limit ? 1 : 0;
    return differing;
}

/**
 * @param a One array.
 * @param b Another array of the same length.
 * @return The largest difference between a cell of one array and the same cell of the other, as a fraction of the largest magnitude in either array: the smallest
 * `tolerance` for which cellsThatDiffer() finds no cell. Zero if every cell of both arrays is zero.
 */
inline double largestRelativeDifference(const std::vector<double>& a, const std::vector<double>& b) {
    double largest = 0.0;
    for (size_t cell = 0; cell < a.size(); ++cell) largest = std::max(largest, std::fabs(a[cell] - b[cell]));
    const double scale = largestMagnitude(a, b);
    return scale > 0.0 ? largest / scale : 0.0;
}

}  // namespace test_arrays

#endif  // CUDABANDED_ARRAYCOMPARISON_H
