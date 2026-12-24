#ifndef CUDABANDED_SERIES_SERIESCOMMANDLINE_H
#define CUDABANDED_SERIES_SERIESCOMMANDLINE_H

/**
 * @file SeriesCommandLine.h
 * @brief The command line of the seriesAnalysis program, and the program itself.
 */

#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../analysis/SeriesAnalyzer.h"

namespace series {

/// @brief Thrown for a command line that cannot be understood; the message says what is wrong.
class UsageError : public std::invalid_argument {
public:
    /// @param what What was wrong with the command line.
    explicit UsageError(const std::string& what) : std::invalid_argument(what) {}
};

/// @brief What the command line asks for.
struct CommandLine {
    std::string file;                  ///< The file of recorded signals, whose first column is the time.
    double startTime;                  ///< The rows before this time are ignored.
    std::vector<size_t> columns;       ///< The signals to analyse, counted from 1 after the time; empty means all.
    size_t windows;                    ///< If at least 2, the number of windows for the check that the answers do not depend on the length of the record.
    bool showCurve;                    ///< Whether to list the divergence curves.
    double stepTolerance;              ///< How much a time step may differ from the usual one, as a fraction of it.
    AnalysisSettings settings;         ///< The settings of the analysis.
};

/**
 * @param arguments The arguments after the program name.
 * @param hardwareThreads How many threads the machine has.
 * @return What they ask for.
 * @throws UsageError if they cannot be understood.
 */
CommandLine parseCommandLine(const std::vector<std::string>& arguments, size_t hardwareThreads);

/// @return The text that says how to use the program.
std::string usageText();

/**
 * @brief Reads the file, analyses the signals and writes the report.
 * @param line What was asked for.
 * @param out Where the report goes.
 * @throws std::runtime_error if the file cannot be read, or a requested signal is not in it.
 */
void runSeriesAnalysis(const CommandLine& line, std::ostream& out);

}  // namespace series

#endif //CUDABANDED_SERIES_SERIESCOMMANDLINE_H
