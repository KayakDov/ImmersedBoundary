#ifndef CUDABANDED_SERIES_SERIESANALYZER_H
#define CUDABANDED_SERIES_SERIESANALYZER_H

/**
 * @file SeriesAnalyzer.h
 * @brief The dimension and the largest Lyapunov exponent of the system behind one recorded signal.
 *
 * A recording holds one orbit of the system and nothing else, so the equations cannot be run on a perturbed copy of the state, which
 * is how LyapunovExponent and AttractorDim work. What is done instead is to rebuild the state from the signal by delay embedding
 * (Takens, 1981) and to measure the geometry of the orbit in it: how the pairs of its points are distributed (the correlation
 * dimension, Grassberger and Procaccia, 1983), whether it crosses itself (false nearest neighbours, Kennel et al., 1992) and how
 * fast its neighbouring branches part (Rosenstein et al., 1993). All of it runs on the host.
 */

#include <optional>
#include <string>
#include <vector>

#include "../estimators/CorrelationDimension.h"
#include "../estimators/DivergenceRate.h"
#include "../estimators/FalseNeighbors.h"
#include "../input/RecordedSeries.h"

namespace series {

/// @brief Everything that can be tuned. Start from recommended() and change what is needed: nothing is hidden in a default.
struct AnalysisSettings {
    size_t maxEmbeddingDimension;                  ///< The largest dimension of the delay vectors that is tried.
    size_t maxPoints;                              ///< The most samples of the thinned signal that are used.
    size_t dimensionReferences;                    ///< How many vectors are paired with all the others to find the correlation dimension.
    size_t neighborReferences;                     ///< How many vectors are used for the false neighbours and the divergence rate.
    double samplesPerDelay;                        ///< About how many samples of the thinned signal one delay spans.
    std::optional<double> delayTime;               ///< The delay, in the time of the file; if absent, `delayFactor` decorrelation times.
    double delayFactor;                            ///< The delay as a multiple of the decorrelation time, when no delay is given. 1.5 keeps the coordinates of a vector apart enough that the exponent does not come out too large.
    double theilerDecays;                          ///< Vectors closer in time than this many decorrelation times are not paired.
    double maxRadius;                              ///< The largest distance counted for the correlation dimension, in standard deviations of the signal; at most 2.
    ScalingSettings scaling;                       ///< How the scaling region of the correlation sum is found; its minPairs is raised to `minPairsPerReference` times the number of references if that is more.
    double minPairsPerReference;                   ///< The scaling region starts where there are at least this many pairs closer than the distance, for each reference vector.
    double saturationTolerance;                    ///< How much the dimension may vary and still be called saturated.
    FalseNeighborRule falseNeighbors;              ///< When a neighbour counts as false.
    double falseNeighborThreshold;                 ///< The embedding dimension is the first in which no more than this fraction are false.
    DivergenceFitSettings divergence;              ///< How the straight part of the divergence curve is chosen.
    double divergenceSpanDelays;                   ///< The divergence curve follows pairs for this many delays.
    std::optional<size_t> lyapunovDimension;       ///< The dimension of the vectors for the divergence rate; if absent, it follows from the other results.
    std::optional<std::pair<double, double>> fitTimes;  ///< The times of the divergence curve to fit; if absent, they are chosen from its shape.
    size_t threads;                                ///< How many threads work.

    /// @param threads How many threads to work on.
    /// @return The settings that suit most recordings.
    static AnalysisSettings recommended(size_t threads);
};

/// @brief What was found for one signal.
struct SignalAnalysis {
    bool analysed = false;                 ///< False if the signal could not be analysed; `problem` says why.
    std::string problem;
    size_t rows = 0;                       ///< The rows of the recording that were used.
    double duration = 0;                   ///< Their time span.
    double recordedStep = 0;               ///< The time between rows.
    SignalScales scales{};                 ///< The autocorrelation scales.
    double halvesDrift = 0;                ///< The difference between the means of the two halves, in standard deviations.
    double independentPoints = 0;          ///< The duration in decorrelation times.
    size_t stride = 0;                     ///< The rows stepped over by one thinned sample.
    size_t delaySamples = 0;               ///< The delay in thinned samples.
    double delayTime = 0;                  ///< The delay in the time of the file.
    size_t vectors = 0;                    ///< The delay vectors of the largest dimension.
    size_t theiler = 0;                    ///< The Theiler window in thinned samples.
    std::vector<DimensionAtEmbedding> dimensions;  ///< The correlation dimension for each dimension of the vectors.
    DimensionVerdict verdict{};            ///< Whether it saturates, and where.
    double ruelle = 0;                     ///< The largest correlation dimension the record could show.
    std::vector<double> falseFractions;    ///< The fractions of false neighbours by dimension.
    size_t falseDimension = 0;             ///< The first dimension without false neighbours, or 0 if there is none.
    bool lyapunovComputed = false;         ///< Whether a divergence curve was made.
    std::vector<double> exponentsElsewhere;///< The exponent found again with the delay a third shorter and a third longer, and with one more dimension of the vectors, where a straight part was found.
    DivergenceCurve curve{};               ///< The divergence curve.
    DivergenceFit fit{};                   ///< The exponent read off it.
    std::vector<std::string> notes;        ///< What the reader should be careful about.
};

/**
 * @param recorded The series; its steps must be even.
 * @param column The signal to analyse, counted from 0.
 * @param settings The settings.
 * @return What was found; a signal that cannot be analysed (constant, too short, never decorrelating) comes back with `analysed`
 *         false and the reason, and is not an exception.
 */
SignalAnalysis analyzeSignal(const RecordedSeries& recorded, size_t column, const AnalysisSettings& settings);

}  // namespace series

#endif //CUDABANDED_SERIES_SERIESANALYZER_H
