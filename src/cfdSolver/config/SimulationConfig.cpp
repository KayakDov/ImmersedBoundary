/**
 * @file SimulationConfig.cpp
 * @ingroup cfd_solver
 * @brief Reads a SimulationConfig from its JSON file. The reading itself is in SimulationConfigLoader.cpp, against the
 * table of settings in SimulationConfigSchema.cpp. Also counts the intervals of a measurement of the Lyapunov exponents, which numerics.total_time holds.
 */

#include "SimulationConfig.h"

#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "PlainText.h"
#include "SimulationConfigSchema.h"

SimulationConfig SimulationConfig::loadFromText(const std::string& text, const std::string& source) {
    return config_schema::loadConfig(text, source).config;
}

SimulationConfig SimulationConfig::loadFromFile(const std::string& path) { return config_schema::loadConfigFile(path).config; }

long long SimulationConfig::stepsToCover(double duration, double timeStep) {
    constexpr double kMostStepsToCount = 1e8;
    if (duration / timeStep > kMostStepsToCount) return (long long)std::ceil(duration / timeStep);
    long long steps = 0;
    double clock = 0.0;
    do {
        clock += timeStep;
        ++steps;
    } while (clock < duration);
    return steps;
}

namespace {

/// How far from a whole number a count of intervals may be, as a part of the count, and still be that number: the rounding of a total time that is written as a decimal.
constexpr double kPartOfAnIntervalThatRoundingMayAdd = 1e-9;

/// @return Whether `intervals`, a count of intervals that is a real number, is a whole number to within rounding.
bool isWholeNumberOfIntervals(double intervals) {
    return std::abs(intervals - std::round(intervals)) <= kPartOfAnIntervalThatRoundingMayAdd * std::max(1.0, std::abs(intervals));
}

/// @return The time that `count` intervals of `intervalTime` each take, as the sentence that names the nearest total times writes it.
std::string timeOfIntervals(double count, double intervalTime) { return plain_text::numberText(count * intervalTime, 10); }

/// @return The whole numbers of intervals, at least one, on either side of `intervals`, as the times that they take: "10000" or "10001"; one time where `intervals` is below one.
std::string nearestTotalTimes(double intervals, double intervalTime) {
    const double below = std::max(1.0, std::floor(intervals)), above = std::max(1.0, std::ceil(intervals));
    return below == above ? timeOfIntervals(below, intervalTime) : timeOfIntervals(below, intervalTime) + " or " + timeOfIntervals(above, intervalTime);
}

} // namespace

std::string SimulationConfig::totalTimeProblem() const {
    const double intervalTime = lyapunovIntervalTime();
    if (!(intervalTime > 0.0)) return "";
    const double intervals = runDuration / intervalTime;
    if (isWholeNumberOfIntervals(intervals) && std::round(intervals) >= 1.0) return "";
    return plain_text::textOf("numerics.total_time is ", plain_text::numberText(runDuration), ", which is ", plain_text::numberText(intervals, 10), " intervals of ", plain_text::numberText(intervalTime, 10),
                              " (lyapunov_exponents.time_steps_per_interval is ", *lyapunov.stepsPerInterval, " and numerics.time_step_size is ", plain_text::numberText(timeStep),
                              "). A measurement takes a whole number of intervals, at least one: give ", nearestTotalTimes(intervals, intervalTime), ".");
}

size_t SimulationConfig::lyapunovIntervals() const {
    const double intervalTime = lyapunovIntervalTime();
    return intervalTime > 0.0 && runDuration > 0.0 ? static_cast<size_t>(std::llround(runDuration / intervalTime)) : 0;
}

namespace config_schema {

LoadedConfig loadConfigFile(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Could not open config file: " + path);
    std::ostringstream text;
    text << in.rdbuf();
    return loadConfig(text.str(), path);
}

} // namespace config_schema
