#ifndef CUDABANDED_TESTSIGNALS_H
#define CUDABANDED_TESTSIGNALS_H

/**
 * @file TestSignals.h
 * @brief Signals whose dimension and Lyapunov exponent are known, to check the analysis of recorded series against.
 *
 * The orbits of the Lorenz and Roessler systems are made in TestSignals.cpp, which CMakeLists.txt compiles with strict floating point. A chaotic
 * orbit grows the smallest rounding difference until it is another orbit, and fast or fused arithmetic, which is the default of the Intel
 * compiler and of any compiler given -march=native, rounds differently from strict arithmetic. Made with strict arithmetic everywhere, the
 * orbit is the same on every computer and every compiler, so a bound that a test puts on its dimension or exponent means the same everywhere.
 */

#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include "ODE/series/input/RecordedSeries.h"

namespace test_signals {

/// @return `rows` times, `step` apart, the first at 1000: the clock of every series made here.
inline std::vector<double> sampleTimes(size_t rows, double step) {
    std::vector<double> times(rows);
    for (size_t k = 0; k < rows; ++k) times[k] = 1000.0 + step * static_cast<double>(k);
    return times;
}

/**
 * @return `rows` rows of the Lorenz system with its usual constants, `step` apart, from the same start every time, after it has settled onto its attractor.
 * Its largest Lyapunov exponent is 0.9056 and its correlation dimension about 2.05. The three coordinates are the signals, and the same on every computer.
 */
RecordedSeries lorenzSeries(size_t rows, double step);

/**
 * @return `rows` rows of the Roessler system with its usual constants, `step` apart, from the same start every time, after it has settled onto its attractor.
 * Its largest Lyapunov exponent is 0.0714 and its correlation dimension about 2.0. The three coordinates are the signals, and the same on every computer.
 * What the estimators find in one orbit of it differs from orbit to orbit: the dimension, from 100000 rows, was 1.48 to 2.08, and 1.87 on average, in 200 orbits
 * that start near this one. A bound on it is therefore a bound for this orbit, which is why it has to be the same orbit everywhere.
 */
RecordedSeries roesslerSeries(size_t rows, double step);

/// @return A series whose one signal is `f(t)` at the times 1000 + step k.
template <class F>
RecordedSeries sampled(F f, size_t rows, double step) {
    std::vector<double> times = sampleTimes(rows, step), values(rows);
    for (size_t k = 0; k < rows; ++k) values[k] = f(times[k], k);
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
