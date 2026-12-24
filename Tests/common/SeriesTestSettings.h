#ifndef CUDABANDED_SERIESTESTSETTINGS_H
#define CUDABANDED_SERIESTESTSETTINGS_H

/**
 * @file SeriesTestSettings.h
 * @brief The settings that the tests of the series analysis share.
 */

#include "ODE/series/analysis/SeriesAnalyzer.h"

namespace test_signals {

/// @return The recommended settings for two threads, with fewer reference vectors, so that a test that analyses a signal is quick.
inline series::AnalysisSettings quickSettings() {
    series::AnalysisSettings settings = series::AnalysisSettings::recommended(2);
    settings.dimensionReferences = 1500;
    settings.neighborReferences = 1000;
    return settings;
}

}  // namespace test_signals

#endif  // CUDABANDED_SERIESTESTSETTINGS_H
