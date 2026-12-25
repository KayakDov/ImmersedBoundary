/**
 * @file TestSignals.cpp
 * @brief The orbits of the Lorenz and Roessler systems that TestSignals.h gives, made with strict floating point.
 *
 * CMakeLists.txt compiles this file, and only this file, without fast math and without fused multiply-adds. A Runge-Kutta step is then a
 * fixed sequence of correctly rounded additions and multiplications, which every compiler and every computer carries out to the same bits,
 * and the orbit that a chaotic system makes from them is the same everywhere. TestSignalsTest.cpp says so if a compiler does not.
 */

#include "common/TestSignals.h"

#include <array>

namespace test_signals {
namespace {

using State = std::array<double, 3>;
using Field = State (*)(const State&);

constexpr int kStepsPerRow = 5;  ///< The integration step is this fraction of the time between two recorded rows.

/// @return The right hand side of the Lorenz system, with its usual constants, at `s`.
State lorenzField(const State& s) {
    return {10.0 * (s[1] - s[0]), s[0] * (28.0 - s[2]) - s[1], s[0] * s[1] - (8.0 / 3.0) * s[2]};
}

/// @return The right hand side of the Roessler system, with its usual constants, at `s`.
State roesslerField(const State& s) {
    return {-s[1] - s[2], s[0] + 0.2 * s[1], 0.2 + s[2] * (s[0] - 5.7)};
}

/// @return `base` moved by `factor` times `slope`.
State shifted(const State& base, const State& slope, double factor) {
    return {base[0] + factor * slope[0], base[1] + factor * slope[1], base[2] + factor * slope[2]};
}

/// @return Coordinate `c` of `s` after a Runge-Kutta step of `h`, whose four slopes are `k`.
double steppedCoordinate(const State& s, double h, const std::array<State, 4>& k, size_t c) {
    return s[c] + h / 6 * (k[0][c] + 2 * k[1][c] + 2 * k[2][c] + k[3][c]);
}

/// @return `s` advanced by `h` along `field`, by the fourth order Runge-Kutta method.
State rk4Step(Field field, const State& s, double h) {
    const State k1 = field(s), k2 = field(shifted(s, k1, h / 2)), k3 = field(shifted(s, k2, h / 2)), k4 = field(shifted(s, k3, h));
    const std::array<State, 4> slopes{k1, k2, k3, k4};
    return {steppedCoordinate(s, h, slopes, 0), steppedCoordinate(s, h, slopes, 1), steppedCoordinate(s, h, slopes, 2)};
}

/// @return `s` after one recorded row, which is `kStepsPerRow` steps of `h`.
State nextRow(Field field, State s, double h) {
    for (int step = 0; step < kStepsPerRow; ++step) s = rk4Step(field, s, h);
    return s;
}

/// @return `s` after the time `settle`, taken a step of `h` at a time.
State settled(Field field, State s, double h, double settle) {
    for (double t = 0; t < settle; t += h) s = rk4Step(field, s, h);
    return s;
}

/// Writes `s` into row `k` of the three signals.
void record(const State& s, size_t k, std::vector<std::vector<double>>& signals) {
    for (size_t c = 0; c < 3; ++c) signals[c][k] = s[c];
}

/// @return The three signals of `rows` rows of the orbit of `field` that is at `s` in the first, with a step of `h` and `kStepsPerRow` steps between rows.
std::vector<std::vector<double>> recorded(Field field, State s, double h, size_t rows) {
    std::vector<std::vector<double>> signals(3, std::vector<double>(rows));
    for (size_t k = 0; k < rows; ++k, s = nextRow(field, s, h)) record(s, k, signals);
    return signals;
}

/**
 * @param field The right hand side of a three dimensional system.
 * @param start Where the orbit starts; its first `settle` time units are not recorded.
 * @param rows How many rows to record.
 * @param step The time between recorded rows; the integration step is a fifth of it.
 * @param settle The time to run before the first recorded row, so that the orbit is on the attractor.
 * @return A series with the three coordinates as its signals, in a clock that starts at 1000.
 */
RecordedSeries orbit(Field field, State start, size_t rows, double step, double settle) {
    const double h = step / kStepsPerRow;
    return RecordedSeries::fromColumns(sampleTimes(rows, step), recorded(field, settled(field, start, h, settle), h, rows));
}

}  // namespace

RecordedSeries lorenzSeries(size_t rows, double step) { return orbit(lorenzField, {1, 1, 1}, rows, step, 50); }

RecordedSeries roesslerSeries(size_t rows, double step) { return orbit(roesslerField, {1, 1, 0.5}, rows, step, 300); }

}  // namespace test_signals
