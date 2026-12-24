#ifndef CUDABANDED_RANDOMNUMBERS_H
#define CUDABANDED_RANDOMNUMBERS_H

/**
 * @file RandomNumbers.h
 * @brief Random numbers for test data, the same on every computer.
 */

#include <random>

namespace test_random {

/// @brief A sequence of random numbers, each between -1 and 1, that starts from a seed and so is the same every time.
class UnitRange {
public:
    /// @param seed What the sequence starts from; the same seed gives the same numbers on every computer.
    explicit UnitRange(unsigned seed) : generator_(seed) {}

    /// @return The next number of the sequence.
    double operator()() { return distribution_(generator_); }

private:
    std::mt19937 generator_;
    std::uniform_real_distribution<double> distribution_{-1.0, 1.0};
};

}  // namespace test_random

#endif  // CUDABANDED_RANDOMNUMBERS_H
