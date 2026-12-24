#ifndef CUDABANDED_SERIES_SERIESREPORT_H
#define CUDABANDED_SERIES_SERIESREPORT_H

/**
 * @file SeriesReport.h
 * @brief The text that says what was found for a recorded signal.
 */

#include <ostream>
#include <string>
#include <vector>

#include "SeriesAnalyzer.h"

namespace series {

/// @brief One analysed signal, with the numbers that name it in the report.
struct NamedAnalysis {
    size_t number;             ///< The signal's number, counted from 1: the column after the time.
    SignalAnalysis analysis;   ///< What was found.
};

/**
 * @brief Writes everything found for one signal.
 * @param out Where to write.
 * @param named The signal and what was found.
 * @param startTime The time the series was read from.
 * @param showCurve Whether to list the divergence curve.
 */
void writeSignalReport(std::ostream& out, const NamedAnalysis& named, double startTime, bool showCurve);

/// @brief Writes one line for each signal: its dimension, its embedding dimension and its largest Lyapunov exponent.
void writeSummary(std::ostream& out, const std::vector<NamedAnalysis>& all);

/// @brief One window of a record that was analysed on its own, for the check that the answers do not depend on the length of the record.
struct WindowResult {
    double fromTime;           ///< Where the window starts.
    double toTime;             ///< Where it ends.
    SignalAnalysis analysis;   ///< What was found in it.
};

/**
 * @brief Writes a table with a line for each window.
 * @param out Where to write.
 * @param title What the windows are.
 * @param windows The windows.
 */
void writeWindowTable(std::ostream& out, const std::string& title, const std::vector<WindowResult>& windows);

/// @return The correlation dimension of an analysis as text: its value, or why there is none.
std::string dimensionText(const SignalAnalysis& a);

/// @return The largest Lyapunov exponent of an analysis as text: its value, or why there is none.
std::string exponentText(const SignalAnalysis& a);

}  // namespace series

#endif //CUDABANDED_SERIES_SERIESREPORT_H
