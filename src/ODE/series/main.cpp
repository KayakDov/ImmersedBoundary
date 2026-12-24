/**
 * @file main.cpp
 * @brief seriesAnalysis: the dimension and the largest Lyapunov exponent of the signals recorded in a file.
 *
 * Usage: seriesAnalysis <file> <startTime> [options]; run it without arguments for the options.
 */

#include <iostream>
#include <thread>
#include <vector>

#include "cli/SeriesCommandLine.h"

/// @return 0, after analysing the recording that the arguments name.
int runProgram(const std::vector<std::string>& arguments) {
    series::runSeriesAnalysis(series::parseCommandLine(arguments, std::thread::hardware_concurrency()), std::cout);
    return 0;
}

/// @return 2, after saying what was wrong with the command line and how to write it.
int reportUsage(const series::UsageError& problem) {
    std::cerr << "seriesAnalysis: " << problem.what() << "\n\n" << series::usageText();
    return 2;
}

/// @return 2 for a command line that was not understood, 1 for any other failure, after saying what went wrong.
int reportProblem(const std::exception& problem) {
    if (const auto* usage = dynamic_cast<const series::UsageError*>(&problem)) return reportUsage(*usage);
    std::cerr << "seriesAnalysis: " << problem.what() << "\n";
    return 1;
}

/// @return 0 if the analysis ran, 2 for a command line that was not understood, 1 for any other failure.
int main(int argc, char** argv) {
    try {
        return runProgram(std::vector<std::string>(argv + 1, argv + argc));
    } catch (const std::exception& problem) {
        return reportProblem(problem);
    }
}
