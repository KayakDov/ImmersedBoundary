#ifndef CUDABANDED_SERIES_SIGNALSCALES_H
#define CUDABANDED_SERIES_SIGNALSCALES_H

/**
 * @file SignalScales.h
 * @brief How fast a recorded signal changes, found from its autocorrelation.
 */

#include <stdexcept>
#include <string>
#include <vector>

namespace series {

/// @brief Thrown when a signal cannot be analysed at all, and the message says why.
class UnsuitableSignal : public std::runtime_error {
public:
    /// @param why Why the signal cannot be analysed.
    explicit UnsuitableSignal(const std::string& why) : std::runtime_error(why) {}
};

/// @brief The time scales of a signal.
struct SignalScales {
    double mean;               ///< The mean of the signal.
    double deviation;          ///< The standard deviation of the signal.
    double decorrelationTime;  ///< The time at which the autocorrelation first falls to 1/e.
    bool crossesZero;          ///< Whether the autocorrelation reaches zero within the search.
    double firstZeroTime;      ///< The time at which the autocorrelation first reaches zero; meaningful only if `crossesZero`.
};

/**
 * @brief Finds the time scales of a signal.
 *
 * The autocorrelation is computed on at most 20000 samples from the middle of the signal, taken at a spacing that gives about
 * twelve samples to the fastest swing, so that a record of millions of rows costs no more than a short one.
 *
 * @param x The signal.
 * @param step The time between its samples.
 * @return Its scales.
 * @throws UnsuitableSignal if the signal is constant, holds fewer than 400 samples, or does not decorrelate within the record.
 */
SignalScales findScales(const std::vector<double>& x, double step);

/**
 * @param z A signal.
 * @param maxLag The largest lag to compute.
 * @return The autocorrelation of `z` at lags 0, 1, ..., stopping early after the first lag at which it is negative.
 */
std::vector<double> autocorrelation(const std::vector<double>& z, size_t maxLag);

/**
 * @param curve A decreasing-then-whatever curve whose first element is 1.
 * @param level A level below 1.
 * @param found Receives whether the curve falls to `level`.
 * @return The index, interpolated between samples, at which the curve first falls to `level`.
 */
double firstCrossing(const std::vector<double>& curve, double level, bool& found);

}  // namespace series

#endif //CUDABANDED_SERIES_SIGNALSCALES_H
