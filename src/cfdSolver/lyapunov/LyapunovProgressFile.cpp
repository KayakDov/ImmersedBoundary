/**
 * @file LyapunovProgressFile.cpp
 * @ingroup cfd_solver
 * @brief Implementation of LyapunovProgressFile.h.
 */

#include "LyapunovProgressFile.h"

#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace lyapunov_progress {

namespace {

/// @return The number `value` in the C format `format` (which has a field width), or "nan" in a field of the same width if it is not a number.
std::string numberIn(const char* format, int width, double value) {
    char text[64];
    if (std::isnan(value)) std::snprintf(text, sizeof text, "%*s", width, "nan");
    else std::snprintf(text, sizeof text, format, value);
    return text;
}

/// @return `text` in a field of `width` characters, at its right end.
std::string rightAligned(const std::string& text, size_t width) { return text.size() >= width ? text : std::string(width - text.size(), ' ') + text; }

/// @return The columns of the exponents of `report`, each led by a space: its exponents, and "nan" for as many as it lacks of the `numExponents`.
std::string exponentColumns(const Report& report, size_t numExponents) {
    std::string columns;
    for (size_t index = 0; index < numExponents; ++index)
        columns += " " + numberIn("%13.6g", 13, index < report.exponents.size() ? report.exponents[index] : std::numeric_limits<double>::quiet_NaN());
    return columns;
}

/// @return What the measurement measures, in the lines for the top of the file: how many intervals at most, when it ends sooner, if it does, and the warm-up.
std::string whatIsMeasured(const LyapunovPlan& plan, double timeStep) {
    const std::string atMost = plan.atMostIfItMayEndEarly();
    std::ostringstream out;
    out << "# " << plan.numExponents << " exponents from " << atMost << plan.numIntervals << " intervals of " << plan.stepsPerInterval << " steps of " << timeStep << " time units ("
        << atMost << static_cast<double>(plan.numIntervals * plan.stepsPerInterval) * timeStep << " time units), perturbations of length " << plan.epsilon << ", after "
        << plan.warmupSteps << " warm-up steps (" << static_cast<double>(plan.warmupSteps) * timeStep << " time units)" << plan.inSinglePrecisionNote() << ".\n";
    if (plan.settling) out << "#" << plan.endsSoonerSentence() << "\n";
    return out.str();
}

/// @return How often the lines come, in a line for the top of the file.
std::string howOftenTheLinesCome(const LyapunovPlan& plan, size_t everyIntervals) {
    return "# A line every " + std::to_string(everyIntervals) + " intervals (" + std::to_string(everyIntervals * plan.stepsPerInterval) +
           " steps) of the measurement, and the warm-up writes one after as many steps.\n";
}

/// @return What the columns and the stages mean, in the lines for the top of the file.
std::string whatTheLinesSay() {
    return "# stage: warm_up, the flow is reaching the attractor, nothing is measured, and the exponents and the dimension are nan; measuring, the exponents are those of the intervals done\n"
           "# so far, an average that settles as the intervals add up; done, what the whole measurement found, which is what the program prints.\n"
           "# steps and flow_time are the unperturbed path's since the start of the warm-up; intervals is how many intervals are done; seconds is the time since the measurement began.\n"
           "# A dimension that equals the number of exponents is only a lower bound: ask for more exponents. A line that begins NOT SETTLED after the done line names the exponents whose latest\n"
           "# estimates still differed by the tolerance when the measurement ended, and says that neither they nor the dimension are to be relied on.\n";
}

} // namespace

namespace {

/// @brief The most that the lines at the top of the file take, however long the description of the run is, and that the line after the last line takes, which names the exponents that did not settle.
constexpr uint64_t kLargestTopBytes = 4096;

/// @brief The most that a line takes before its columns of exponents: the stage, the steps, the flow time, the intervals, the seconds, and the dimension, with room for numbers wider than their columns.
constexpr uint64_t kLargestBytesBesideTheExponents = 128;

/// @brief The most that the column of one exponent takes, with the space before it.
constexpr uint64_t kLargestBytesOfAnExponent = 16;

/// @brief Throws if `plan` and `everyIntervals` cannot make a stretch of steps.
void requireAStretch(const LyapunovPlan& plan, size_t everyIntervals) {
    if (everyIntervals == 0 || plan.stepsPerInterval == 0) throw std::invalid_argument("a progress file needs a line at least every interval, and an interval of at least one step");
}

/// @return How many stretches of `stretch` steps, the last of them shorter if need be, `steps` steps take; the warm-up in each precision ends a stretch of its own.
size_t stretchesOf(size_t steps, size_t stretch) { return (steps + stretch - 1) / stretch; }

} // namespace

size_t linesOfTheFile(const LyapunovPlan& plan, size_t everyIntervals) {
    requireAStretch(plan, everyIntervals);
    const size_t stretch = everyIntervals * plan.stepsPerInterval;
    return stretchesOf(plan.singlePrecisionWarmupSteps, stretch) + stretchesOf(plan.warmupStepsInThePrecisionOfTheRun(), stretch) + plan.numIntervals / everyIntervals + 1;
}

uint64_t largestFileBytes(const LyapunovPlan& plan, size_t everyIntervals) {
    const uint64_t lineBytes = kLargestBytesBesideTheExponents + kLargestBytesOfAnExponent * plan.numExponents;
    return kLargestTopBytes + static_cast<uint64_t>(linesOfTheFile(plan, everyIntervals)) * lineBytes;
}

std::string commentLines(const LyapunovPlan& plan, double timeStep, size_t everyIntervals, const std::string& runDescription) {
    std::string lines = "# Lyapunov.dat: the progress of a measurement of the Lyapunov exponents, written while it goes.\n";
    if (!runDescription.empty()) lines += "# " + runDescription + "\n";
    return lines + whatIsMeasured(plan, timeStep) + howOftenTheLinesCome(plan, everyIntervals) + whatTheLinesSay();
}

std::string columnNames(size_t numExponents) {
    char head[96];
    std::snprintf(head, sizeof head, "%-9s %9s %12s %9s %11s", "# stage", "steps", "flow_time", "intervals", "seconds");
    std::string names = head;
    for (size_t index = 1; index <= numExponents; ++index) names += " " + rightAligned("lambda_" + std::to_string(index), 13);
    return names + " " + rightAligned("dimension", 11);
}

std::string lineOf(const Report& report, size_t numExponents) {
    char head[96];
    std::snprintf(head, sizeof head, "%-9s %9zu %12.4f %9zu %11.1f", report.stage, report.steps, report.flowTime, report.intervalsDone, report.seconds);
    return std::string(head) + exponentColumns(report, numExponents) + " " + numberIn("%11.5f", 11, report.exponents.empty() ? std::numeric_limits<double>::quiet_NaN() : report.dimension);
}

ProgressFile::ProgressFile(std::filesystem::path path, const LyapunovPlan& plan, double timeStep, size_t everyIntervals, std::string runDescription)
    : path_(std::move(path)), plan_(plan), timeStep_(timeStep), everyIntervals_(everyIntervals), runDescription_(std::move(runDescription)), begun_(std::chrono::steady_clock::now()) {
    if (everyIntervals == 0) throw std::invalid_argument("a progress file needs a line at least every interval");
}

double ProgressFile::secondsSinceTheStart() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - begun_).count(); }

void ProgressFile::warmedUp(size_t steps) {
    write({kWarmUp, steps, static_cast<double>(steps) * timeStep_, 0, secondsSinceTheStart(), {}, std::numeric_limits<double>::quiet_NaN()});
}

void ProgressFile::measured(size_t intervalsDone, const std::vector<double>& exponents, double dimension) {
    const size_t steps = plan_.warmupSteps + intervalsDone * plan_.stepsPerInterval;
    write({kMeasuring, steps, static_cast<double>(steps) * timeStep_, intervalsDone, secondsSinceTheStart(), exponents, dimension});
}

void ProgressFile::finished(const LyapunovResult& result) {
    const size_t steps = plan_.warmupSteps + result.intervalsTaken * plan_.stepsPerInterval;
    write({kDone, steps, static_cast<double>(steps) * timeStep_, result.intervalsTaken, secondsSinceTheStart(), result.exponents, result.dimension});
    if (result.anyUnsettled()) writeLine("# " + unsettledSentence(result, plan_));
}

LyapunovProgress ProgressFile::listener() {
    return {everyIntervals_, [this](size_t steps) { warmedUp(steps); },
            [this](size_t intervalsDone, const std::vector<double>& exponents, double dimension) { measured(intervalsDone, exponents, dimension); }};
}

void ProgressFile::open() {
    out_.open(path_);
    if (!out_) throw std::runtime_error("cannot make " + path_.string() + ", where the progress of the measurement is to be written");
    out_ << commentLines(plan_, timeStep_, everyIntervals_, runDescription_) << columnNames(plan_.numExponents) << "\n";
}

void ProgressFile::write(const Report& report) { writeLine(lineOf(report, plan_.numExponents)); }

void ProgressFile::writeLine(const std::string& line) {
    if (givenUp_) return;
    if (!out_.is_open()) open();
    out_ << line << std::endl;
    if (!out_) noteThatItCannotBeWritten();
}

void ProgressFile::noteThatItCannotBeWritten() {
    givenUp_ = true;
    std::cerr << "Lyapunov progress: " << path_.string() << " can no longer be written, so it stops here. The measurement goes on, and prints what it finds when it is done.\n";
}

} // namespace lyapunov_progress
