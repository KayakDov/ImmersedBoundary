#include "SignalScales.h"

#include <algorithm>
#include <cmath>
#include <optional>

#include "../util/Moments.h"

namespace series {

namespace {

constexpr size_t kChunk = 20000;         ///< The most samples the autocorrelation is computed on.
constexpr size_t kMinSamples = 400;      ///< The fewest samples a signal may have.
constexpr double kSamplesPerSwing = 12;  ///< How many samples the fastest swing gets in the autocorrelation.
constexpr double kTwoPi = 6.283185307179586;

/// @brief Whether an autocorrelation curve falls to a level, and the time at which it first does.
struct Crossing {
    bool found;
    double time;
};

/// @return The root mean square of the differences between consecutive samples of `x`.
double rmsIncrement(const std::vector<double>& x) {
    double squares = 0;
    for (size_t i = 1; i < x.size(); ++i) squares += (x[i] - x[i - 1]) * (x[i] - x[i - 1]);
    return std::sqrt(squares / static_cast<double>(x.size() - 1));
}

/// @return A spacing, in samples, that gives about twelve samples to the fastest swing of a signal with these moments.
size_t spacingFor(const Moments& moments, double increment, double step, size_t samples) {
    const double swing = kTwoPi * moments.deviation * step / increment;
    const double spacing = std::floor(swing / (step * kSamplesPerSwing));
    const double widest = static_cast<double>(samples / kMinSamples);
    return static_cast<size_t>(std::max(1.0, std::min(spacing, widest)));
}

/// @return `count` samples of `x` from the middle of it, `spacing` rows apart.
std::vector<double> middleSamples(const std::vector<double>& x, size_t spacing, size_t count) {
    std::vector<double> z(count);
    const size_t first = (x.size() - (count - 1) * spacing - 1) / 2;
    for (size_t k = 0; k < count; ++k) z[k] = x[first + k * spacing];
    return z;
}

/// @return Whether a signal sampled `spacing` rows apart is long enough to be decorrelated by the search.
bool canWiden(size_t spacing, size_t samples) { return samples / (spacing * 8) >= kMinSamples; }

/// @return The correlation of `z` with itself `lag` samples later.
double lagCorrelation(const std::vector<double>& z, size_t lag, const Moments& moments) {
    double sum = 0;
    for (size_t i = 0; i + lag < z.size(); ++i) sum += (z[i] - moments.mean) * (z[i + lag] - moments.mean);
    return sum / (static_cast<double>(z.size() - lag) * moments.deviation * moments.deviation);
}

/// @return The index of the first element after the first that is at or below `level`, or the size of the curve if there is none.
size_t firstAtOrBelow(const std::vector<double>& curve, double level) {
    for (size_t i = 1; i < curve.size(); ++i) if (curve[i] <= level) return i;
    return curve.size();
}

/// @return The index, interpolated between samples i - 1 and i, at which the curve falls to `level`.
double interpolatedCrossing(const std::vector<double>& curve, size_t i, double level) {
    return static_cast<double>(i - 1) + (curve[i - 1] - level) / (curve[i - 1] - curve[i]);
}

/// @return Where the autocorrelation first falls to `level`, with one index of it lasting `unit` of time.
Crossing crossingOf(const std::vector<double>& rho, double level, double unit) {
    bool found = false;
    const double index = firstCrossing(rho, level, found);
    return {found, index * unit};
}

/// @brief Throws if the signal holds too few samples to find its scales.
void requireSamples(const std::vector<double>& x) {
    if (x.size() < kMinSamples) throw UnsuitableSignal("the signal holds fewer than 400 samples");
}

/// @brief Throws if the signal is constant.
void requireVariation(const Moments& moments, double increment) {
    if (!(moments.deviation > 1e-13 * std::max(1.0, std::fabs(moments.mean))) || increment == 0)
        throw UnsuitableSignal("the signal is constant, so it has no dimension to find");
}

/// @brief Throws if the spacing cannot be widened any further.
void requireRoomToWiden(size_t spacing, size_t samples) {
    if (!canWiden(spacing, samples)) throw UnsuitableSignal("the signal does not decorrelate within the record: it drifts, or the record is shorter than its slowest swing");
}

/// @return The autocorrelation of the middle of the signal taken `spacing` rows apart.
std::vector<double> autocorrelationAt(const std::vector<double>& x, size_t spacing) {
    const size_t count = std::min(kChunk, x.size() / spacing);
    return autocorrelation(middleSamples(x, spacing, count), count / 4);
}

/// @return The scales of a signal with these moments and the times at which its autocorrelation falls to 1/e and to zero.
SignalScales scalesFrom(const Moments& moments, const Crossing& decay, const Crossing& zero) {
    return {moments.mean, moments.deviation, decay.time, zero.found, zero.time};
}

/// @return The scales, if the autocorrelation at this spacing falls to 1/e.
std::optional<SignalScales> scalesAt(const std::vector<double>& x, double step, const Moments& moments, size_t spacing) {
    const std::vector<double> rho = autocorrelationAt(x, spacing);
    const double unit = static_cast<double>(spacing) * step;
    const Crossing decay = crossingOf(rho, std::exp(-1.0), unit);
    if (!decay.found) return std::nullopt;
    return scalesFrom(moments, decay, crossingOf(rho, 0.0, unit));
}

/// @return The scales, found by widening the spacing eightfold until the autocorrelation falls to 1/e.
SignalScales searchScales(const std::vector<double>& x, double step, const Moments& moments, size_t spacing) {
    for (;; spacing *= 8) {
        if (const std::optional<SignalScales> found = scalesAt(x, step, moments, spacing)) return *found;
        requireRoomToWiden(spacing, x.size());
    }
}

}  // namespace

std::vector<double> autocorrelation(const std::vector<double>& z, size_t maxLag) {
    const Moments moments = momentsOf(z);
    std::vector<double> rho(1, 1.0);
    for (size_t lag = 1; lag <= maxLag && rho.back() >= 0; ++lag) rho.push_back(lagCorrelation(z, lag, moments));
    return rho;
}

double firstCrossing(const std::vector<double>& curve, double level, bool& found) {
    const size_t i = firstAtOrBelow(curve, level);
    found = i < curve.size();
    return found ? interpolatedCrossing(curve, i, level) : 0;
}

SignalScales findScales(const std::vector<double>& x, double step) {
    requireSamples(x);
    const Moments moments = momentsOf(x);
    const double increment = rmsIncrement(x);
    requireVariation(moments, increment);
    return searchScales(x, step, moments, spacingFor(moments, increment, step, x.size()));
}

}  // namespace series
