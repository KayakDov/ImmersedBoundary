#ifndef CUDABANDED_TESTSIGNALS_H
#define CUDABANDED_TESTSIGNALS_H

/**
 * @file TestSignals.h
 * @brief Signals whose dimension and Lyapunov exponent are known, to check the analysis of recorded series against.
 */

#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include "ODE/series/input/RecordedSeries.h"

namespace test_signals {

using State = std::array<double, 3>;

/// @brief The Lorenz system with its usual constants; its largest Lyapunov exponent is 0.9056 and its correlation dimension about 2.05.
inline State lorenz(const State& s) {
    return {10.0 * (s[1] - s[0]), s[0] * (28.0 - s[2]) - s[1], s[0] * s[1] - (8.0 / 3.0) * s[2]};
}

/// @brief The Roessler system with its usual constants; its largest Lyapunov exponent is 0.0714 and its correlation dimension about 2.0.
inline State roessler(const State& s) {
    return {-s[1] - s[2], s[0] + 0.2 * s[1], 0.2 + s[2] * (s[0] - 5.7)};
}

/// @return `s` advanced by `h` along `field`, by the fourth order Runge-Kutta method.
template <class Field>
State rk4Step(Field field, const State& s, double h) {
    auto shifted = [&](const State& base, const State& slope, double factor) {
        return State{base[0] + factor * slope[0], base[1] + factor * slope[1], base[2] + factor * slope[2]};
    };
    const State k1 = field(s), k2 = field(shifted(s, k1, h / 2)), k3 = field(shifted(s, k2, h / 2)), k4 = field(shifted(s, k3, h));
    return {s[0] + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]), s[1] + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
            s[2] + h / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])};
}

/**
 * @param field The right hand side of a three dimensional system.
 * @param start Where the orbit starts; its first `settle` time units are not recorded.
 * @param rows How many rows to record.
 * @param step The time between recorded rows; the integration step is a fifth of it.
 * @param settle The time to run before the first recorded row, so that the orbit is on the attractor.
 * @return A series with the three coordinates as its signals, in a clock that starts at 1000.
 */
template <class Field>
RecordedSeries orbit(Field field, State start, size_t rows, double step, double settle) {
    const double h = step / 5;
    State s = start;
    for (double t = 0; t < settle; t += h) s = rk4Step(field, s, h);
    std::vector<double> times(rows);
    std::vector<std::vector<double>> signals(3, std::vector<double>(rows));
    for (size_t k = 0; k < rows; ++k) {
        times[k] = 1000.0 + step * static_cast<double>(k);
        for (size_t c = 0; c < 3; ++c) signals[c][k] = s[c];
        for (int sub = 0; sub < 5; ++sub) s = rk4Step(field, s, h);
    }
    return RecordedSeries::fromColumns(std::move(times), std::move(signals));
}

/// @return `rows` rows of the Lorenz system, `step` apart.
inline RecordedSeries lorenzSeries(size_t rows, double step) { return orbit(lorenz, {1, 1, 1}, rows, step, 50); }

/// @return `rows` rows of the Roessler system, `step` apart.
inline RecordedSeries roesslerSeries(size_t rows, double step) { return orbit(roessler, {1, 1, 0.5}, rows, step, 300); }

/// @return A series whose one signal is `f(t)` at the times 1000 + step k.
template <class F>
RecordedSeries sampled(F f, size_t rows, double step) {
    std::vector<double> times(rows), values(rows);
    for (size_t k = 0; k < rows; ++k) {
        times[k] = 1000.0 + step * static_cast<double>(k);
        values[k] = f(times[k], k);
    }
    return RecordedSeries::fromColumns(std::move(times), {std::move(values)});
}

/// @return A sine of the given period: a limit cycle, of dimension 1 and Lyapunov exponent 0.
inline RecordedSeries sineSeries(size_t rows, double step, double period) {
    return sampled([=](double t, size_t) { return std::sin(6.283185307179586 * t / period); }, rows, step);
}

/// @return The sum of two sines whose periods are not in a rational ratio: motion on a torus, of dimension 2 and Lyapunov exponent 0.
inline RecordedSeries twoFrequencySeries(size_t rows, double step, double period) {
    const double second = period * 1.6180339887498949;
    return sampled([=](double t, size_t) { return std::sin(6.283185307179586 * t / period) + std::sin(6.283185307179586 * t / second); }, rows, step);
}

/// @return White noise: no low dimensional attractor, so its correlation dimension keeps growing with the embedding dimension.
inline RecordedSeries noiseSeries(size_t rows, double step, unsigned seed) {
    std::mt19937_64 engine(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    return sampled([&](double, size_t) { return normal(engine); }, rows, step);
}

/// @return The same 100000 rows of the Lorenz system, 0.01 apart, every time it is asked for, made once.
inline const RecordedSeries& sharedLorenz() {
    static const RecordedSeries series = lorenzSeries(100000, 0.01);
    return series;
}

/// @return The same 100000 rows of the Roessler system, 0.05 apart, every time it is asked for, made once.
inline const RecordedSeries& sharedRoessler() {
    static const RecordedSeries series = roesslerSeries(100000, 0.05);
    return series;
}

}  // namespace test_signals

#endif //CUDABANDED_TESTSIGNALS_H
