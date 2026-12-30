/**
 * @file SpeedMeasurement.cpp
 * @ingroup cfd_solver
 * @brief Implementation of the report of a rehearsal.
 */

#include "SpeedMeasurement.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <limits>
#include <sstream>
#include <stdexcept>

#include "src/cfdSolver/config/SimulationConfigSchema.h"

namespace resource_estimate {

namespace {

/// @return The value with three significant digits, such as "1.84", "51.2" or "512".
std::string threeDigits(double value) {
    char text[32];
    std::snprintf(text, sizeof text, value < 9.995 ? "%.2f" : (value < 99.95 ? "%.1f" : "%.0f"), value);
    return text;
}

/// @return What the run writes while it goes, in words: a checkpoint every so many steps, or only the checkpoint at its end.
std::string checkpointWords(const SimulationConfig& config) {
    if (config.checkpointEvery == kNoCheckpointsWhileRunning) return "no checkpoint while the run goes";
    return "a checkpoint every " + std::to_string(config.checkpointEvery) + " steps";
}

/// @return The sentences about what the timed steps leave out of the projection and what they include.
std::string notIncluded(const SimulationConfig& config) {
    std::string text = "Not included, and added to this: writing the files (" + checkpointWords(config) +
                       ", the lines of Serie.dat and History.dat, and everything written at the end of the run) and printing. "
                       "The timed steps do include the work that a run does on the GPUs at every step: the time scheme, the quantities that Serie.dat and History.dat record, "
                       "and the time averages, where those are on.";
    if (config.runConservationChecks)
        text += " The conservation check, which a run makes every " + std::to_string(config.conservationCheckEvery) +
                " steps (diagnostics.print_conservation_checks_to_terminal_every_this_many_time_steps), takes longer than an ordinary step and is not in the timing.";
    return text;
}

/// @return The sentence on how long all the runs take, when the file asks for several, with a space before it; otherwise nothing.
std::string timeOfAllTheRuns(const Estimate& estimate, double secondsOfOneRun) {
    if (estimate.runs <= 1) return "";
    const bool mayEndEarly = estimate.measurement && estimate.measurement->settling;
    return " The file asks for " + describeTheRuns(estimate) + ", so " + (mayEndEarly ? "up to " : "") + "about " + humanDuration(secondsOfOneRun * (double)estimate.runsInARow()) + " in all.";
}

} // namespace

bool anotherStepIsToBeTimed(const SpeedPlan& plan, int timedSteps, double secondsTimed) {
    return timedSteps < plan.mostTimedSteps && (timedSteps < plan.fewestTimedSteps || secondsTimed < plan.secondsToSpend);
}

namespace {

/// @throws std::invalid_argument if the plan asks for a negative warm-up, no timed step, fewer at most than at least, or a negative number of seconds.
void requireUsable(const SpeedPlan& plan) {
    if (plan.warmUpSteps < 0 || plan.fewestTimedSteps < 1 || plan.mostTimedSteps < plan.fewestTimedSteps || plan.secondsToSpend < 0.0)
        throw std::invalid_argument("a rehearsal needs a warm-up of no steps or more, one timed step or more, no fewer at most than at least, and no negative seconds");
}

/// @return The seconds that `step` takes.
double secondsOf(const std::function<void()>& step) {
    const auto started = std::chrono::steady_clock::now();
    step();
    return secondsSince(started);
}

/// @brief Adds a timed step of `seconds` to what the measurement holds.
void recordStep(SpeedMeasurement& measurement, double seconds) {
    ++measurement.timedSteps;
    measurement.fastestStepSeconds = std::min(measurement.fastestStepSeconds, seconds);
    measurement.slowestStepSeconds = std::max(measurement.slowestStepSeconds, seconds);
}

/// @return The seconds that `step` took, which it has recorded in `measurement` as a timed step.
double timeAndRecordAStep(const std::function<void()>& step, SpeedMeasurement& measurement) {
    const double seconds = secondsOf(step);
    recordStep(measurement, seconds);
    return seconds;
}

/// @return The seconds that all the timed steps took together; every one of them is recorded in `measurement`.
double timeTheSteps(const SpeedPlan& plan, const std::function<void()>& step, SpeedMeasurement& measurement) {
    double total = 0.0;
    while (anotherStepIsToBeTimed(plan, measurement.timedSteps, total)) total += timeAndRecordAStep(step, measurement);
    return total;
}

/// @return A measurement that has timed no step, which records the warm-up of `plan` and the precision of the numbers.
SpeedMeasurement noStepTimedYet(const SpeedPlan& plan, Precision precision) {
    SpeedMeasurement measurement;
    measurement.warmUpSteps = plan.warmUpSteps;
    measurement.precision = precision;
    measurement.fastestStepSeconds = std::numeric_limits<double>::infinity();
    return measurement;
}

} // namespace

double secondsSince(std::chrono::steady_clock::time_point started) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(); }

SpeedMeasurement withSetupSeconds(SpeedMeasurement measurement, double setupSeconds) {
    measurement.setupSeconds = setupSeconds;
    return measurement;
}

SpeedMeasurement timeSteps(const SpeedPlan& plan, Precision precision, const std::function<void()>& step) {
    requireUsable(plan);
    SpeedMeasurement measurement = noStepTimedYet(plan, precision);
    for (int taken = 0; taken < plan.warmUpSteps; ++taken) step();
    measurement.secondsPerStep = timeTheSteps(plan, step, measurement) / measurement.timedSteps;
    return measurement;
}

std::string humanDuration(double seconds) {
    struct Unit {
        const char* name;
        double seconds;
        double largestValue;
    };
    const Unit units[] = {{"ms", 0.001, 999.5}, {"s", 1.0, 59.95}, {"min", 60.0, 59.95}, {"h", 3600.0, 23.95}, {"days", 86400.0, 1e300}};
    for (const Unit& unit : units) {
        const double value = seconds / unit.seconds;
        if (value < unit.largestValue) return threeDigits(value) + " " + unit.name;
    }
    return threeDigits(seconds / 86400.0) + " days";
}

namespace {

/// @return The paragraph on how long the setting up takes.
std::string settingUpParagraph(const SpeedMeasurement& measurement, const Estimate& estimate) {
    return "Setting up: " + humanDuration(measurement.setupSeconds) + ", for building the mesh, the fields and the solvers and setting the starting flow. A " + kindOfWork(estimate) +
           " does that once.";
}

/// @return The paragraph on how long a step takes, and how well the timed steps agree.
std::string steppingParagraph(const SpeedMeasurement& measurement) {
    std::ostringstream steps;
    steps << "Stepping: " << humanDuration(measurement.secondsPerStep) << " a step in " << precisionName(measurement.precision)
          << " precision, the mean of " << measurement.timedSteps << " steps timed after " << measurement.warmUpSteps << " warm-up steps (the fastest took "
          << humanDuration(measurement.fastestStepSeconds) << ", the slowest " << humanDuration(measurement.slowestStepSeconds) << ").";
    return steps.str();
}

/// @return The steps of the measurement that are taken in single precision, which the rehearsal in single precision times; none where the measurement was not rehearsed there, or takes none.
long long stepsInSinglePrecision(const SpeedMeasurement& measurement, const Estimate& estimate) {
    return measurement.inSinglePrecision && estimate.measurement ? (long long)estimate.measurement->singlePrecisionWarmupSteps : 0;
}

/// @return The seconds that the steps of the start-up take, which are in single precision where the measurement takes steps there, and in the precision of the run otherwise.
double startUpSeconds(const SpeedMeasurement& measurement, const Estimate& estimate) {
    const bool inSinglePrecision = stepsInSinglePrecision(measurement, estimate) > 0;
    return (inSinglePrecision ? measurement.inSinglePrecision->secondsPerStep : measurement.secondsPerStep) * (double)estimate.startUp.steps;
}

/// @return The seconds of stepping that the run, or the measurement, takes once: the steps of the start-up, and its other steps in the precision of the run at the mean time of a timed step, and those in single precision at the mean time of a timed step there.
double steppingSeconds(const SpeedMeasurement& measurement, const Estimate& estimate) {
    const long long single = stepsInSinglePrecision(measurement, estimate);
    return startUpSeconds(measurement, estimate) + measurement.secondsPerStep * (double)(estimate.steps - single) + (single > 0 ? measurement.inSinglePrecision->secondsPerStep * (double)single : 0.0);
}

/// @return What the time of stepping of the run, or the measurement, includes beyond the steps that were counted before it: the steps of the start-up, with a space before; nothing if there are none.
std::string theStartUpIsIncluded(const Estimate& estimate) {
    if (estimate.startUp.steps == 0) return "";
    return " The time of stepping includes " + std::to_string(estimate.startUp.steps) + " more steps, those of the start-up.";
}

/// @return The seconds of setting up that the run, or the measurement, takes once: the solver of the run, and the one in single precision if the measurement takes steps there.
double settingUpSeconds(const SpeedMeasurement& measurement, const Estimate& estimate) {
    return measurement.setupSeconds + (stepsInSinglePrecision(measurement, estimate) > 0 ? measurement.inSinglePrecision->setupSeconds : 0.0);
}

/// @return The seconds that the run, or the measurement, takes once: its stepping, and the setting up.
double secondsOfOne(const SpeedMeasurement& measurement, const Estimate& estimate) { return steppingSeconds(measurement, estimate) + settingUpSeconds(measurement, estimate); }

/// @return What the steps and the setting up of one run, or one measurement, add up to, such as "about 51.2 s of stepping and 1.84 s of setting up, 53.0 s in all."
std::string aboutHowLong(const SpeedMeasurement& measurement, const Estimate& estimate) {
    return "about " + humanDuration(steppingSeconds(measurement, estimate)) + " of stepping and " + humanDuration(settingUpSeconds(measurement, estimate)) + " of setting up, " +
           humanDuration(secondsOfOne(measurement, estimate)) + " in all.";
}

/// @return How long a step in single precision takes and how well the timed steps agree, as steppingParagraph() says it of the steps of the run.
std::string singlePrecisionStepping(const SpeedMeasurement& single) {
    std::ostringstream text;
    text << humanDuration(single.secondsPerStep) << " a step, the mean of " << single.timedSteps << " steps timed (the fastest took " << humanDuration(single.fastestStepSeconds) << ", the slowest "
         << humanDuration(single.slowestStepSeconds) << ")";
    return text.str();
}

/// @return The paragraph on the warm-up steps that are taken in single precision: how many, how long a step takes there, and how long the setting up of that solver takes; nothing where there are none.
std::string singlePrecisionParagraph(const SpeedMeasurement& measurement, const Estimate& estimate) {
    const long long steps = stepsInSinglePrecision(measurement, estimate);
    if (steps == 0) return "";
    return "Single precision: the first " + std::to_string(steps) + " steps of the warm-up take " + singlePrecisionStepping(*measurement.inSinglePrecision) + ", and setting up that solver takes " +
           humanDuration(measurement.inSinglePrecision->setupSeconds) + ".";
}

/// @return The paragraph on how long the run takes, and how long all the runs take when the file asks for several.
std::string runParagraph(const SpeedMeasurement& measurement, const Estimate& estimate) {
    return "The run: at most " + std::to_string(estimate.steps) + " steps, so " + aboutHowLong(measurement, estimate) + theStartUpIsIncluded(estimate) +
           " It takes fewer steps if every residual falls below numerics.stop_early_when_largest_residual_is_below first." + timeOfAllTheRuns(estimate, secondsOfOne(measurement, estimate));
}

/// @return What follows the steps of a measurement that several engines share: that they are the steps of the busiest engine, in a row; nothing for one solver.
std::string onTheBusiestEngine(const Estimate& estimate) {
    return estimate.engines() > 1 ? " in a row on the busiest of " + std::to_string(estimate.engines()) + " engines" : "";
}

/// @return The paragraph on how long the measurement of the Lyapunov exponents takes: the steps of the warm-up and of each path that the busiest engine has, and how long all the measurements take when the file asks for several.
std::string measurementParagraph(const SpeedMeasurement& measurement, const Estimate& estimate) {
    const LyapunovPlan& plan = *estimate.measurement;
    return "The measurement: " + plan.atMostIfItMayEndEarly() + std::to_string(estimate.steps) + " steps" + onTheBusiestEngine(estimate) + ", which are " + std::to_string(plan.warmupSteps) +
           " of warm-up and then " + std::to_string(engine_shares::mostPathsOfAnEngine(plan.numExponents + 1, estimate.engines())) + " paths times " + plan.atMostIfItMayEndEarly() +
           std::to_string(plan.numIntervals) + " intervals times " + std::to_string(plan.stepsPerInterval) + " steps, so " + (plan.settling ? "if it takes all of them, " : "") +
           aboutHowLong(measurement, estimate) + plan.endsSoonerSentence() + theStartUpIsIncluded(estimate) + timeOfAllTheRuns(estimate, secondsOfOne(measurement, estimate));
}

/// @return What the timed steps of a measurement that several engines share stand for, with a space before it; nothing for one solver.
std::string whatTheTimedStepsStandFor(const Estimate& estimate) {
    if (estimate.engines() < 2) return "";
    return " The steps timed are the first engine's, which stands for the others, so the engines are taken to be equally fast, and the copies of the paths to and from the GPUs of the other engines, "
           "which are two for each path of such an engine at every interval, are not timed.";
}

/// @return The sentences about what the timed steps leave out of the projection of a measurement of the Lyapunov exponents, and what a timed step is.
std::string notIncludedInTheMeasurement(const Estimate& estimate) {
    return "Not included, and added to this: the orthonormalization of the perturbations at the end of each interval, the copying of each path into the solver and out of it (once for each path "
           "at every interval), and printing. Each timed step is one step of the time scheme in the solver." + whatTheTimedStepsStandFor(estimate);
}

/// @return The first line of the report of how long a run or a measurement takes.
std::string headOfTheSpeedReport(const Estimate& estimate) {
    if (estimate.measurement) return "How long this measurement of the Lyapunov exponents takes on this computer, from a rehearsal of a few steps (nothing was written):";
    return "How long this run takes on this computer, from a rehearsal of a few steps (nothing was written):";
}

/// @return The paragraph on the whole of what the file asks for.
std::string wholeParagraph(const SpeedMeasurement& measurement, const Estimate& estimate) {
    return estimate.measurement ? measurementParagraph(measurement, estimate) : runParagraph(measurement, estimate);
}

} // namespace

std::string renderSpeed(const SpeedMeasurement& measurement, const Estimate& estimate, const SimulationConfig& config) {
    std::ostringstream out;
    out << "\n" << config_schema::wrapText(headOfTheSpeedReport(estimate), 100, "") << "\n";
    for (const std::string& paragraph : {settingUpParagraph(measurement, estimate), steppingParagraph(measurement), singlePrecisionParagraph(measurement, estimate), wholeParagraph(measurement, estimate)})
        if (!paragraph.empty()) out << config_schema::wrapText(paragraph, 100, "  ") << "\n";
    out << config_schema::wrapText(estimate.measurement ? notIncludedInTheMeasurement(estimate) : notIncluded(config), 100, "  ");
    return out.str();
}

} // namespace resource_estimate
