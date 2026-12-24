#include "DelayEmbedding.h"

#include <algorithm>
#include <cmath>

#include "../util/Moments.h"

namespace series {

namespace {

constexpr double kFewestSamplesPerDelay = 4;  ///< A delay that spans fewer samples than this loses the shape of the orbit.
constexpr size_t kFewestVectors = 100;

/// @return The stride that gives `samplesPerDelay` samples to the delay, raised towards `maxPoints` but not past the coarsest allowed.
size_t chooseStride(size_t rows, double recordedStep, const EmbeddingChoice& choice) {
    const double wanted = std::floor(choice.delayTime / (recordedStep * choice.samplesPerDelay) + 0.5);
    const double coarsest = std::floor(choice.delayTime / (recordedStep * kFewestSamplesPerDelay));
    const double forPoints = std::ceil(static_cast<double>(rows) / static_cast<double>(choice.maxPoints));
    return static_cast<size_t>(std::max(1.0, std::max(wanted, std::min(forPoints, coarsest))));
}

/// @return The delay in samples of the thinned signal, at least one.
size_t delaySamplesFor(double delayTime, double step) { return static_cast<size_t>(std::max(1.0, std::floor(delayTime / step + 0.5))); }

/// @return The number of samples either side of a vector that are too close in time to count as its neighbours.
size_t theilerFor(const EmbeddingChoice& choice, const SignalScales& scales, const DelayEmbedding& e) {
    const size_t decays = static_cast<size_t>(std::ceil(choice.theilerDecays * scales.decorrelationTime / e.step));
    return std::max(decays, (e.maxDimension - 1) * e.delay);
}

/// @brief Sets the delay, the largest dimension and the Theiler window, which follow from the stride and the step.
void setDelay(DelayEmbedding& e, const SignalScales& scales, const EmbeddingChoice& choice) {
    e.delay = delaySamplesFor(choice.delayTime, e.step);
    e.maxDimension = choice.maxDimension;
    e.theiler = theilerFor(choice, scales, e);
}

/// @return An embedding that has its stride, step, delay and Theiler window, and no vectors yet.
DelayEmbedding geometry(const std::vector<double>& x, double recordedStep, const SignalScales& scales, const EmbeddingChoice& choice) {
    DelayEmbedding e;
    e.stride = chooseStride(x.size(), recordedStep, choice);
    e.step = recordedStep * static_cast<double>(e.stride);
    setDelay(e, scales, choice);
    return e;
}

/// @brief Throws if `count` vectors are too few for vectors of the largest dimension and this delay.
void requireEnoughVectors(const DelayEmbedding& e, size_t count) {
    if (count < (e.maxDimension - 1) * e.delay + kFewestVectors) throw UnsuitableSignal("the record is too short for vectors of this size and delay");
}

/// @brief Fills the vectors with the first `count` thinned samples of x, shifted to mean 0 and scaled to deviation 1, and notes the rows used.
void fillNormalized(DelayEmbedding& e, const std::vector<double>& x, size_t count) {
    const Moments moments = momentsOfStrided(x, 0, e.stride, count);
    e.usedRows = (count - 1) * e.stride + 1;
    e.z.resize(count);
    for (size_t k = 0; k < count; ++k) e.z[k] = static_cast<float>((x[k * e.stride] - moments.mean) / moments.deviation);
}

}  // namespace

DelayEmbedding makeEmbedding(const std::vector<double>& x, double recordedStep, const SignalScales& scales, const EmbeddingChoice& choice) {
    DelayEmbedding e = geometry(x, recordedStep, scales, choice);
    const size_t count = std::min(choice.maxPoints, (x.size() - 1) / e.stride + 1);
    requireEnoughVectors(e, count);
    fillNormalized(e, x, count);
    return e;
}

}  // namespace series
