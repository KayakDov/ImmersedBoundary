/**
 * @file SpeedMeasurement.cpp
 * @ingroup cfd_solver
 * @brief Implementation of the report of a rehearsal.
 */

#include "SpeedMeasurement.h"

#include <cstdio>
#include <sstream>

#include "SimulationConfigSchema.h"

namespace resource_estimate {

namespace {

/// @return The value with three significant digits, such as "1.84", "51.2" or "512".
std::string threeDigits(double value) {
    char text[32];
    std::snprintf(text, sizeof text, value < 9.995 ? "%.2f" : (value < 99.95 ? "%.1f" : "%.0f"), value);
    return text;
}

/// @return The sentences about what the timed steps leave out of the projection and what they include.
std::string notIncluded(const SimulationConfig& config) {
    std::string text = "Not included, and added to this: writing the files (a checkpoint every " + std::to_string(config.checkpointEvery) +
                       " steps, the lines of Serie.dat and History.dat, and everything written at the end of the run) and printing. "
                       "The timed steps do include the work that a run does on the GPUs at every step: the time scheme, the quantities that Serie.dat and History.dat record, "
                       "and the time averages, where those are on.";
    if (config.runConservationChecks)
        text += " The conservation check, which a run makes every " + std::to_string(config.conservationCheckEvery) +
                " steps (diagnostics.conservation_check_every_this_many_time_steps), takes longer than an ordinary step and is not in the timing.";
    return text;
}

} // namespace

bool anotherStepIsToBeTimed(const SpeedPlan& plan, int timedSteps, double secondsTimed) {
    return timedSteps < plan.mostTimedSteps && (timedSteps < plan.fewestTimedSteps || secondsTimed < plan.secondsToSpend);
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

std::string renderSpeed(const SpeedMeasurement& measurement, const Estimate& estimate, const SimulationConfig& config) {
    const double stepping = measurement.secondsPerStep * (double)estimate.steps;
    std::ostringstream steps;
    steps << "Stepping: " << humanDuration(measurement.secondsPerStep) << " a step in " << (measurement.precision == Precision::Single ? "single" : "double")
          << " precision, the mean of " << measurement.timedSteps << " steps timed after " << measurement.warmUpSteps << " warm-up steps (the fastest took "
          << humanDuration(measurement.fastestStepSeconds) << ", the slowest " << humanDuration(measurement.slowestStepSeconds) << ").";
    std::ostringstream run;
    run << "The run: at most " << estimate.steps << " steps, so about " << humanDuration(stepping) << " of stepping and " << humanDuration(measurement.setupSeconds)
        << " of setting up, " << humanDuration(stepping + measurement.setupSeconds) << " in all.";
    if (estimate.stopsAtStepLimit) run << " That is the limit that numerics.maximum_number_of_time_steps sets; the run may end sooner if every residual falls below numerics.stop_early_when_largest_residual_is_below.";
    else run << " It takes fewer steps if every residual falls below numerics.stop_early_when_largest_residual_is_below first.";

    const std::string indent = "  ";
    std::ostringstream out;
    out << "\nHow long this run takes on this computer, from a rehearsal of a few steps (nothing was written):\n\n";
    out << config_schema::wrapText("Setting up: " + humanDuration(measurement.setupSeconds) +
                                   ", for building the mesh, the fields and the solvers and setting the starting flow. A run does that once.", 100, indent) << "\n";
    out << config_schema::wrapText(steps.str(), 100, indent) << "\n";
    out << config_schema::wrapText(run.str(), 100, indent) << "\n";
    out << config_schema::wrapText(notIncluded(config), 100, indent);
    return out.str();
}

} // namespace resource_estimate
