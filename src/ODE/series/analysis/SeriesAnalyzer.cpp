#include "SeriesAnalyzer.h"

#include <algorithm>
#include <cmath>
#include <sstream>

#include "../util/Moments.h"

namespace series {

namespace {

constexpr size_t kMaxDivergenceSteps = 400;
constexpr size_t kMinDivergenceSteps = 40;
constexpr double kLargestSteadyDrift = 0.2;

/// @return The text of a number with `digits` significant digits.
std::string numberText(double value, int digits) {
    std::ostringstream out;
    out.precision(digits);
    out << value;
    return out.str();
}

/// @return The difference between the means of the two halves of `x`, in units of `deviation`.
double halvesDrift(const std::vector<double>& x, double deviation) {
    const size_t half = x.size() / 2;
    double first = 0, second = 0;
    for (size_t i = 0; i < half; ++i) { first += x[i]; second += x[x.size() - 1 - i]; }
    return std::fabs(second - first) / static_cast<double>(half) / deviation;
}

/// @return A phrase for the end of the reason why `x` cannot be analysed, if `x` drifts, and nothing if it does not.
std::string driftHint(const std::vector<double>& x) {
    const double deviation = x.size() < 4 ? 0.0 : momentsOf(x).deviation;
    if (!(deviation > 0)) return "";
    const double drift = halvesDrift(x, deviation);
    if (drift <= kLargestSteadyDrift) return "";
    return " (the means of the two halves of the signal differ by " + numberText(drift, 2) + " standard deviations: it may still be settling, so start later)";
}

/// @return The embedding choice for a delay.
EmbeddingChoice choiceWithDelay(double delay, const AnalysisSettings& settings) {
    return {delay, settings.samplesPerDelay, settings.maxEmbeddingDimension, settings.maxPoints, settings.theilerDecays};
}

/// @return The embedding choice that follows from the settings and the scales.
EmbeddingChoice choiceFor(const SignalScales& scales, const AnalysisSettings& settings) {
    return choiceWithDelay(settings.delayTime ? *settings.delayTime : settings.delayFactor * scales.decorrelationTime, settings);
}

/// @brief Fills in what describes the recording.
void describeRecord(SignalAnalysis& a, const RecordedSeries& recorded, const std::vector<double>& x) {
    a.rows = recorded.rows();
    a.duration = recorded.times().back() - recorded.times().front();
    a.recordedStep = recorded.step();
    a.halvesDrift = halvesDrift(x, a.scales.deviation);
    a.independentPoints = a.duration / a.scales.decorrelationTime;
}

/// @brief Fills in what describes the embedding.
void describeEmbedding(SignalAnalysis& a, const DelayEmbedding& e) {
    a.stride = e.stride;
    a.delaySamples = e.delay;
    a.delayTime = static_cast<double>(e.delay) * e.step;
    a.vectors = e.vectors();
    a.theiler = e.theiler;
}

/// @brief Fills in what describes the signal and the embedding made of it.
void describe(SignalAnalysis& a, const RecordedSeries& recorded, const std::vector<double>& x, const DelayEmbedding& e) {
    describeRecord(a, recorded, x);
    describeEmbedding(a, e);
}

/// @return The dimension of the vectors in which the divergence rate is measured, or 0 if there is no sign of a low dimensional system.
size_t lyapunovDimensionFor(const SignalAnalysis& a, const AnalysisSettings& settings) {
    if (settings.lyapunovDimension) return std::min(*settings.lyapunovDimension, settings.maxEmbeddingDimension);
    const size_t base = a.falseDimension ? a.falseDimension : (a.verdict.saturated ? a.verdict.embeddingDimension + 1 : 0);
    return base ? std::min(std::max<size_t>(base, 3), settings.maxEmbeddingDimension) : 0;
}

/// @return How many samples the divergence curve follows the pairs for.
size_t divergenceSteps(const DelayEmbedding& e, const AnalysisSettings& settings) {
    const size_t wanted = static_cast<size_t>(settings.divergenceSpanDelays * static_cast<double>(e.delay));
    const size_t room = e.vectors() / 10;
    return std::min({std::max(wanted, kMinDivergenceSteps), kMaxDivergenceSteps, room});
}

/// @return The index of the sample of the curve nearest the time, kept inside the curve.
size_t indexAtTime(const DivergenceCurve& curve, double time) {
    const double index = std::floor(time / curve.time[1] + 0.5);
    return std::min(curve.time.size() - 1, static_cast<size_t>(std::max(0.0, index)));
}

/// @brief Fits the divergence curve at the times the settings give, or where its shape says.
DivergenceFit fitCurve(const DivergenceCurve& curve, const AnalysisSettings& settings) {
    if (!settings.fitTimes) return fitDivergence(curve, settings.divergence);
    return fitDivergenceBetween(curve, indexAtTime(curve, settings.fitTimes->first), indexAtTime(curve, settings.fitTimes->second));
}

/// @brief Adds the text to the notes if the condition holds.
void noteIf(SignalAnalysis& a, bool condition, const std::string& text) {
    if (condition) a.notes.push_back(text);
}

/// @return The caution for a record that is too short.
std::string shortRecordNote(const SignalAnalysis& a) {
    return "the record covers only " + numberText(a.independentPoints, 3) + " decorrelation times: too short for reliable estimates; record a longer signal";
}

/// @return The caution for a signal whose halves differ.
std::string driftNote(const SignalAnalysis& a) {
    return "the means of the two halves differ by " + numberText(a.halvesDrift, 2) + " standard deviations: the signal is not stationary, so start later or compare windows";
}

/// @return The caution for a dimension that is higher than the record can show.
std::string ruelleNote(const SignalAnalysis& a) {
    return "the dimension found is above " + numberText(a.ruelle, 3) + ", the most that a record of this length can show";
}

/// @return The caution for a signal with no sign of a low dimensional system.
std::string noStructureNote() {
    return "no low dimensional structure was found (the dimension keeps growing and the neighbours stay false): noise, a system of high dimension, or a record that is too short";
}

/// @return Whether rows were left unused to keep the work in bounds.
bool leftRowsUnused(const SignalAnalysis& a, const AnalysisSettings& settings) {
    return a.rows > a.vectors * a.stride + (settings.maxEmbeddingDimension - 1) * a.delaySamples * a.stride + a.stride;
}

/// @return The caution for a record of which only the first rows were used.
std::string partialRecordNote(const SignalAnalysis& a, size_t availableRows) {
    return "only the first " + std::to_string(a.vectors * a.stride) + " of " + std::to_string(availableRows) + " rows were used, to keep the work in bounds; compare windows to use the rest";
}

/// @brief Adds the cautions that follow from what was found.
void addNotes(SignalAnalysis& a, const AnalysisSettings& settings, size_t availableRows) {
    noteIf(a, a.independentPoints < 100, shortRecordNote(a));
    noteIf(a, a.halvesDrift > kLargestSteadyDrift, driftNote(a));
    noteIf(a, a.verdict.saturated && a.verdict.dimension > a.ruelle, ruelleNote(a));
    noteIf(a, !a.verdict.saturated && !a.falseDimension, noStructureNote());
    noteIf(a, leftRowsUnused(a, settings), partialRecordNote(a, availableRows));
}

/// @return The divergence curve of the embedding `e` in vectors of `dimension`.
DivergenceCurve curveIn(const DelayEmbedding& e, size_t dimension, const AnalysisSettings& settings) {
    const size_t references = std::min(settings.neighborReferences, e.vectors() / 2);
    return divergenceCurve(e, dimension, references, divergenceSteps(e, settings), settings.threads);
}

/// @return The exponent found in the embedding `e` in vectors of `dimension`, if its curve has a straight part.
std::optional<double> exponentIn(const DelayEmbedding& e, size_t dimension, const AnalysisSettings& settings) {
    const DivergenceFit fit = fitCurve(curveIn(e, dimension, settings), settings);
    return fit.found ? std::optional<double>(fit.rate) : std::nullopt;
}

/// @brief Adds to `rates` the exponents in dimensions `dimension` and one more, in the embedding `e`.
void addExponents(std::vector<double>& rates, const DelayEmbedding& e, size_t dimension, const AnalysisSettings& settings) {
    for (size_t m = dimension; m <= std::min(dimension + 1, settings.maxEmbeddingDimension); ++m)
        if (std::optional<double> rate = exponentIn(e, m, settings)) rates.push_back(*rate);
}

/// @brief Adds the exponents found with the delay scaled by `factor`; does nothing if that delay leaves too few vectors.
void addExponentsWithDelay(SignalAnalysis& a, const std::vector<double>& x, double recordedStep, size_t dimension, double factor, const AnalysisSettings& settings) {
    try {
        const DelayEmbedding other = makeEmbedding(x, recordedStep, a.scales, choiceWithDelay(a.delayTime * factor, settings));
        addExponents(a.exponentsElsewhere, other, dimension, settings);
    } catch (const UnsuitableSignal&) {
        return;
    }
}

/// @brief Finds the exponent again with other delays and one more dimension, to show how much it depends on those choices.
void measureSensitivity(SignalAnalysis& a, const std::vector<double>& x, double recordedStep, size_t dimension, const AnalysisSettings& settings) {
    for (double factor : {2.0 / 3.0, 4.0 / 3.0}) addExponentsWithDelay(a, x, recordedStep, dimension, factor, settings);
}

/// @brief Adds the exponent found in vectors of one more dimension than `dimension`, if the settings allow it.
void addNextDimensionExponent(SignalAnalysis& a, const DelayEmbedding& e, size_t dimension, const AnalysisSettings& settings) {
    if (dimension >= settings.maxEmbeddingDimension) return;
    if (std::optional<double> rate = exponentIn(e, dimension + 1, settings)) a.exponentsElsewhere.push_back(*rate);
}

/// @brief Measures the divergence curve in vectors of `dimension` and fits it.
void fitDivergenceOf(SignalAnalysis& a, const DelayEmbedding& e, size_t dimension, const AnalysisSettings& settings) {
    a.curve = curveIn(e, dimension, settings);
    a.fit = fitCurve(a.curve, settings);
    a.lyapunovComputed = true;
}

/// @brief Measures how much the exponent depends on the dimension and the delay.
void measureRobustness(SignalAnalysis& a, const DelayEmbedding& e, const std::vector<double>& x, double recordedStep, size_t dimension, const AnalysisSettings& settings) {
    addNextDimensionExponent(a, e, dimension, settings);
    measureSensitivity(a, x, recordedStep, dimension, settings);
}

/// @brief Notes that the divergence rate was not measured for want of a dimension.
void noteNoDimension(SignalAnalysis& a) {
    a.notes.push_back("the divergence rate was not measured, because no embedding dimension was found; give one with --lyap-dim");
}

/// @brief Measures the divergence rate if there is a dimension to measure it in.
void measureDivergence(SignalAnalysis& a, const DelayEmbedding& e, const std::vector<double>& x, double recordedStep, const AnalysisSettings& settings) {
    const size_t dimension = lyapunovDimensionFor(a, settings);
    if (!dimension) return noteNoDimension(a);
    fitDivergenceOf(a, e, dimension, settings);
    if (!a.fit.found) return;
    measureRobustness(a, e, x, recordedStep, dimension, settings);
}

/// @return The scaling settings with the least number of pairs raised to suit the number of references.
ScalingSettings scalingFor(const AnalysisSettings& settings, size_t references) {
    ScalingSettings scaling = settings.scaling;
    scaling.minPairs = std::max<std::uint64_t>(scaling.minPairs, static_cast<std::uint64_t>(settings.minPairsPerReference * static_cast<double>(references)));
    return scaling;
}

/// @brief Finds the correlation dimension at each embedding and whether it saturates.
void estimateDimensions(SignalAnalysis& a, const DelayEmbedding& e, const AnalysisSettings& settings) {
    const size_t references = std::min(settings.dimensionReferences, e.vectors());
    a.dimensions = correlationDimensions(countPairs(e, references, settings.maxRadius, settings.threads), scalingFor(settings, references));
    a.verdict = saturation(a.dimensions, settings.saturationTolerance);
}

/// @brief Finds the fraction of false nearest neighbours at each embedding, and the dimension they point to.
void estimateFalseNeighbors(SignalAnalysis& a, const DelayEmbedding& e, const AnalysisSettings& settings) {
    a.falseFractions = falseNeighborFractions(e, std::min(settings.neighborReferences, e.vectors()), settings.falseNeighbors, settings.threads);
    a.falseDimension = embeddingDimensionFrom(a.falseFractions, settings.falseNeighborThreshold);
}

/// @brief Runs the three estimators on the embedding.
void estimate(SignalAnalysis& a, const DelayEmbedding& e, const std::vector<double>& x, double recordedStep, const AnalysisSettings& settings) {
    estimateDimensions(a, e, settings);
    a.ruelle = ruelleLimit(a.independentPoints);
    estimateFalseNeighbors(a, e, settings);
    measureDivergence(a, e, x, recordedStep, settings);
}

/// @brief Sets the limits on the sizes of the vectors, the points and the references.
void useDefaultSizes(AnalysisSettings& s) {
    s.maxEmbeddingDimension = 10;
    s.maxPoints = 100000;
    s.dimensionReferences = 20000;
    s.neighborReferences = 5000;
    s.samplesPerDelay = 10;
}

/// @brief Sets the delay, which follows the decorrelation time, and the Theiler window.
void useDefaultDelay(AnalysisSettings& s) {
    s.delayTime = std::nullopt;
    s.delayFactor = 1.5;
    s.theilerDecays = 3;
}

/// @brief Sets how the correlation sums are read.
void useDefaultCorrelation(AnalysisSettings& s) {
    s.maxRadius = 1.0;
    s.scaling = {1000, 0.05, 8, 12, 0.5, 0.05, 0.2};
    s.minPairsPerReference = 1.0;
    s.saturationTolerance = 0.2;
}

/// @brief Sets the rule that makes a neighbour false, and the fraction that is few enough.
void useDefaultFalseNeighbors(AnalysisSettings& s) {
    s.falseNeighbors = {10.0, 2.0};
    s.falseNeighborThreshold = 0.05;
}

/// @brief Sets how the divergence curve is followed and fitted.
void useDefaultDivergence(AnalysisSettings& s) {
    s.divergence = {0.7, 0.1, 0.6, 4};
    s.divergenceSpanDelays = 20;
    s.lyapunovDimension = std::nullopt;
    s.fitTimes = std::nullopt;
}

/// @brief Sets the sizes, the delay and the Theiler window.
void useEmbeddingDefaults(AnalysisSettings& s) {
    useDefaultSizes(s);
    useDefaultDelay(s);
}

/// @brief Sets how the three estimators read the embedding.
void useEstimatorDefaults(AnalysisSettings& s) {
    useDefaultCorrelation(s);
    useDefaultFalseNeighbors(s);
    useDefaultDivergence(s);
}

/// @brief Describes the analysis of `recorded` that is not specific to the signal, and runs the estimators.
void analyseWith(SignalAnalysis& a, const RecordedSeries& recorded, const std::vector<double>& x, const DelayEmbedding& e, const AnalysisSettings& settings) {
    describe(a, recorded, x, e);
    estimate(a, e, x, recorded.step(), settings);
    addNotes(a, settings, recorded.rows());
    a.analysed = true;
}

/// @return The analysis of one column of the recording; throws UnsuitableSignal if the column cannot be analysed.
SignalAnalysis analysed(const RecordedSeries& recorded, size_t column, const AnalysisSettings& settings) {
    SignalAnalysis a;
    const std::vector<double>& x = recorded.signal(column);
    a.scales = findScales(x, recorded.step());
    analyseWith(a, recorded, x, makeEmbedding(x, recorded.step(), a.scales, choiceFor(a.scales, settings)), settings);
    return a;
}

/// @return An analysis that says why the signal could not be analysed.
SignalAnalysis failed(const UnsuitableSignal& why, const std::vector<double>& x) {
    SignalAnalysis a;
    a.problem = why.what() + driftHint(x);
    return a;
}

}  // namespace

AnalysisSettings AnalysisSettings::recommended(size_t threads) {
    AnalysisSettings s;
    useEmbeddingDefaults(s);
    useEstimatorDefaults(s);
    s.threads = std::max<size_t>(threads, 1);
    return s;
}

SignalAnalysis analyzeSignal(const RecordedSeries& recorded, size_t column, const AnalysisSettings& settings) {
    try {
        return analysed(recorded, column, settings);
    } catch (const UnsuitableSignal& why) {
        return failed(why, recorded.signal(column));
    }
}

}  // namespace series
