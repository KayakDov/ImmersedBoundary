/**
 * @file CfdLyapunovReport.cpp
 * @ingroup cfd_solver
 * @brief The plan that a configuration asks for, and the text that the cfdSolver program prints when it measures the Lyapunov exponents. Nothing here needs a GPU.
 */

#include "CfdLyapunov.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <stdexcept>

#include "ODE/series/util/Moments.h"
#include "src/cfdSolver/config/PlainText.h"
#include "src/cfdSolver/config/SimulationConfigSchema.h"
#include "src/cfdSolver/runs/RunWords.h"
#include "src/cfdSolver/runs/SeveralRuns.h"

namespace {

/**
 * @param count A number from a configuration.
 * @param name What it counts, for the refusal.
 * @return `count` as a size.
 * @throws std::invalid_argument if `count` is negative.
 */
size_t nonNegativeCount(int count, const char* name) {
    if (count < 0) throw std::invalid_argument(std::string(name) + " is " + std::to_string(count) + ", and must not be negative");
    return static_cast<size_t>(count);
}

/// @return The plan that `settings` give, which must all be given.
LyapunovPlan planOf(const LyapunovSettings& settings) {
    return {nonNegativeCount(*settings.numExponents, "number_of_exponents_to_find"), nonNegativeCount(*settings.numIntervals, "number_of_intervals"),
            nonNegativeCount(*settings.stepsPerInterval, "time_steps_per_interval"), *settings.epsilon, nonNegativeCount(*settings.warmupSteps, "warm_up_time_steps_before_measuring"),
            nonNegativeCount(settings.singlePrecisionWarmupSteps, "warm_up_time_steps_taken_in_single_precision")};
}

/// @return The size of a state and the precision of the run, as the first lines of the report say them.
std::string describeState(const LyapunovResult& result, const SimulationConfig& config) {
    std::ostringstream out;
    out << "  State: " << result.stateSize << " numbers per point, in " << precisionName(config.precision) << " precision, on a grid of "
        << plain_text::countsText(config.gridIntervals, " x ") << " intervals\n";
    return out.str();
}

/// @return What the report says of the start-up before the warm-up: its steps and their time step, and "and then"; nothing for a run without a start-up.
std::string startUpNote(const SimulationConfig& config) {
    if (!config.hasStartUp()) return "";
    return plain_text::textOf(config.startUpSteps(), " start-up steps of ", plain_text::numberText(config.startUpTimeStep), " and then ");
}

/// @return The length of the run as the report says it: the intervals, the steps in them, the time they add up to, and the start-up, the warm-up and the perturbations.
std::string describeRun(const LyapunovResult& result, const LyapunovPlan& plan, const SimulationConfig& config) {
    std::ostringstream out;
    out << "  Run: " << plan.numIntervals << " intervals of " << plan.stepsPerInterval << " steps of " << config.timeStep << " = " << result.timeMeasured
        << " time units, after " << startUpNote(config) << plan.warmupSteps << " warm-up steps" << plan.inSinglePrecisionNote() << "; perturbations of length " << plan.epsilon << "\n";
    return out.str();
}

/// @return The line that says at which constants the run was made, for a file with ranges; nothing for any other.
std::string describeConstants(const SimulationConfig& config) {
    return config.sweep.axes().empty() ? "" : "  Constants: " + config.sweep.describePoint((size_t)config.sweepPoint - 1) + "\n";
}

/// @return What follows the file's name in the first line of the report: which run it is, if the file asks for several.
std::string nameOfTheRun(const SimulationConfig& config) {
    return config.totalRuns() > 1 ? ", " + run_words::nameOf(config) : "";
}

/// @return The line that says where the measurement was made, if it was shared between engines: how many, and on which GPUs; nothing for one solver.
std::string describeEngines(const SimulationConfig& config) {
    if (!config.lyapunov.gpuOfEachEngine) return "";
    std::ostringstream out;
    out << "  Engines: " << config.lyapunov.engines() << ", each a complete solver, on GPUs " << plain_text::commaSeparated(plain_text::numbersAsText(*config.lyapunov.gpuOfEachEngine))
        << "; the paths of the measurement were shared between them\n";
    return out.str();
}

/// @return The line that says what the exponent at `index`, counting from zero, is.
std::string exponentLine(size_t index, double exponent) {
    std::ostringstream out;
    out << "  lambda " << index + 1 << " = " << exponent << "\n";
    return out.str();
}

/// @return The note that exponents out of decreasing order have not settled, or nothing if they are in order. Estimates come largest first only once the run is long enough.
std::string unsettledNote(const std::vector<double>& exponents) {
    if (std::is_sorted(exponents.begin(), exponents.end(), std::greater<double>())) return "";
    return "  The exponents are not in decreasing order: they have not settled, so the run is too short (or two of them are nearly equal). Use more intervals.\n";
}

/// @return One line for each exponent, the sum of them all, and the note on whether they have settled.
std::string listExponents(const LyapunovResult& result) {
    std::ostringstream out;
    for (size_t index = 0; index < result.exponents.size(); ++index) out << exponentLine(index, result.exponents[index]);
    out << "  Sum of the exponents = " << std::accumulate(result.exponents.begin(), result.exponents.end(), 0.0) << "\n";
    out << unsettledNote(result.exponents);
    return out.str();
}

/// @return The note that perturbations die out when the largest of the exponents is negative, or nothing. A short run, or one that starts off the attractor, can show this of a flow that is not steady.
std::string dyingPerturbationsNote(const std::vector<double>& exponents) {
    if (exponents.empty() || *std::max_element(exponents.begin(), exponents.end()) >= 0.0) return "";
    return "  The largest exponent is negative: perturbations die out, as they do when the flow settles to a steady state. A short run, or one that starts off the attractor, shows this too.\n";
}

/// @return Whether the dimension of the result is only a lower bound: the exponents do not add up to a negative number, so more of them are needed.
bool isOnlyABound(const LyapunovResult& result) { return result.dimension >= static_cast<double>(result.exponents.size()); }

/// @return What the dimension is, and when it is a bound and not a value: with a sum of exponents that is not negative, more exponents are needed.
std::string describeDimension(const LyapunovResult& result) {
    std::ostringstream out;
    out << dyingPerturbationsNote(result.exponents);
    const bool bound = isOnlyABound(result);
    out << "  Kaplan-Yorke dimension " << (bound ? ">= " : "= ") << result.dimension << (bound ? "  (the exponents do not add up to a negative number: ask for more of them)\n" : "\n");
    return out.str();
}

constexpr size_t kLabelWidth = 11;   ///< The width of the first column of the table over the runs, which holds the run number or what the row says.
constexpr size_t kColumnWidth = 12;  ///< The width of every other column of the table.
constexpr size_t kReportWidth = 100; ///< The width that a note of the report is wrapped to, so that it fits a terminal of 100 columns.

/// @return `value` with five significant digits, as the table over the runs prints it.
std::string tableNumber(double value) {
    std::ostringstream out;
    out << std::setprecision(5) << value;
    return out.str();
}

/// @return One row of the table: `label` and then each of `cells`, which are right-aligned in columns.
std::string tableRow(const std::string& label, const std::vector<std::string>& cells) {
    std::ostringstream out;
    out << "  " << std::left << std::setw(kLabelWidth) << label << std::right;
    for (const std::string& cell : cells) out << std::setw(kColumnWidth) << cell;
    return out.str() + "\n";
}

/// @return The cells of the head of the table: the dimension, and a lambda for each of `count` exponents.
std::vector<std::string> headCells(size_t count) {
    std::vector<std::string> cells = {"dimension"};
    for (size_t index = 0; index < count; ++index) cells.push_back("lambda " + std::to_string(index + 1));
    return cells;
}

/// @return The cells of the row of a run: its dimension, with ">= " before one that is only a lower bound, and its exponents.
std::vector<std::string> cellsOfRun(const LyapunovResult& result) {
    std::vector<std::string> cells = {(isOnlyABound(result) ? ">= " : "") + tableNumber(result.dimension)};
    for (const double exponent : result.exponents) cells.push_back(tableNumber(exponent));
    return cells;
}

/// @return The values that the runs found in column `column` of the table: the dimension for 0, and for n the exponent n, which is lambda n.
std::vector<double> columnOf(const std::vector<LyapunovResult>& results, size_t column) {
    std::vector<double> values;
    for (const LyapunovResult& result : results) values.push_back(column == 0 ? result.dimension : result.exponents.at(column - 1));
    return values;
}

/// @return Whether the dimension of any of the runs is only a lower bound.
bool anyDimensionIsOnlyABound(const std::vector<LyapunovResult>& results) { return std::any_of(results.begin(), results.end(), isOnlyABound); }

/// @return The mean of the values that the runs found in column `column` of the table, as a cell: a lower bound, marked >=, if the column is the dimension and a run gave only a bound.
std::string meanCell(const std::vector<LyapunovResult>& results, size_t column) {
    const bool bound = column == 0 && anyDimensionIsOnlyABound(results);
    return (bound ? ">= " : "") + tableNumber(series::momentsOf(columnOf(results, column)).mean);
}

/// @return The deviation of the values that the runs found in column `column`, as a cell: a dash for a dimension that some run gave only as a bound.
std::string deviationCell(const std::vector<LyapunovResult>& results, size_t column) {
    if (column == 0 && anyDimensionIsOnlyABound(results)) return "-";
    return tableNumber(series::momentsOf(columnOf(results, column)).deviation);
}

/// @return One cell for each column of the table: what `cellOf` makes from the runs and the number of the column.
std::vector<std::string> cellsOfEveryColumn(const std::vector<LyapunovResult>& results, std::string (*cellOf)(const std::vector<LyapunovResult>&, size_t)) {
    std::vector<std::string> cells;
    for (size_t column = 0; column <= results.front().exponents.size(); ++column) cells.push_back(cellOf(results, column));
    return cells;
}

/// @return The cells that name the constants of the head of the table, one for each constant that the file loops over, by the short name, such as "grashof" for physics.grashof; none for a
/// file that does not.
std::vector<std::string> constantHeads(const SimulationConfig& config) {
    std::vector<std::string> cells;
    for (const Sweep::Axis& axis : config.sweep.axes()) cells.push_back(plain_text::lastPartOf(axis.setting));
    return cells;
}

/// @return The cells that give the constants of point `point`, counting from 0, for the rows of the runs there; none for a file that has no range.
std::vector<std::string> constantCells(const SimulationConfig& config, size_t point) {
    std::vector<std::string> cells;
    for (const double value : config.sweep.valuesAt(point)) cells.push_back(tableNumber(value));
    return cells;
}

/// @return The rows of the runs at one point, `results` being the results of those runs, whose numbers begin at `firstRun`; and, if there is more than one run, the mean and the deviation of them.
std::string rowsOfThePoint(const std::vector<LyapunovResult>& results, size_t firstRun, const std::vector<std::string>& constants) {
    std::string rows;
    for (size_t index = 0; index < results.size(); ++index) rows += tableRow(std::to_string(firstRun + index), plain_text::concatenated({constants, cellsOfRun(results[index])}));
    if (results.size() < 2) return rows;
    return rows + tableRow("mean", plain_text::concatenated({constants, cellsOfEveryColumn(results, meanCell)})) + tableRow("deviation", plain_text::concatenated({constants, cellsOfEveryColumn(results, deviationCell)}));
}

/// @return The results of the runs at point `point`, counting from 0.
std::vector<LyapunovResult> resultsAtThePoint(const std::vector<LyapunovResult>& results, const SimulationConfig& config, size_t point) {
    const size_t starts = (size_t)config.numberOfRuns;
    return std::vector<LyapunovResult>(results.begin() + (long)(point * starts), results.begin() + (long)((point + 1) * starts));
}

/// @return The table over the runs: a head, a row for each run, and the mean and the deviation of each column, for each point of the ranges where the file has some.
std::string tableOverTheRuns(const std::vector<LyapunovResult>& results, const SimulationConfig& config) {
    std::string table = tableRow("run", plain_text::concatenated({constantHeads(config), headCells(results.front().exponents.size())}));
    for (size_t point = 0; point < config.sweep.points(); ++point)
        table += rowsOfThePoint(resultsAtThePoint(results, config, point), point * (size_t)config.numberOfRuns + 1, constantCells(config, point));
    return table;
}

/// @return `text` as a note of the report: wrapped to the width of the report, each line indented by two spaces.
std::string noteOfTheReport(const std::string& text) { return config_schema::wrapText(text, kReportWidth, "  "); }

/// @return The note that says what the rows are and how the deviation is worked out.
std::string whatTheRowsAre(const SimulationConfig& config) {
    if (config.sweep.axes().empty()) return "  The deviation divides by the number of runs.\n";
    if (config.numberOfRuns == 1)
        return noteOfTheReport("The columns before the dimension give the constants of the point that each run was made at; each point has one run, so there is no mean or deviation.");
    return noteOfTheReport("The columns before the dimension give the constants of the point. The mean and the deviation under the runs of a point are over those runs, and the deviation "
                           "divides by the number of them.");
}

/// @return The notes under the table: what the rows are, and what a dimension marked >= is.
std::string notesUnderTheTable(const std::vector<LyapunovResult>& results, const SimulationConfig& config) {
    std::string notes = whatTheRowsAre(config);
    if (anyDimensionIsOnlyABound(results))
        notes += "  >= marks a dimension that is only a lower bound, because the exponents of that run do not add up to a negative number: ask for more of them. The mean of a dimension "
                 "with one is a lower bound too, and it has no deviation.\n";
    return notes;
}

} // namespace

void LyapunovPlan::requireUsable() const {
    if (numExponents < 1 || numIntervals < 1 || stepsPerInterval < 1) throw std::invalid_argument("a measurement needs at least one exponent, one interval and one step in an interval");
    if (!(epsilon > 0.0) || !std::isfinite(epsilon)) throw std::invalid_argument("the length of the perturbations must be a positive number");
    if (singlePrecisionWarmupSteps > warmupSteps) throw std::invalid_argument("the warm-up steps taken in single precision are some of the warm-up steps, so there cannot be more of them");
}

std::string LyapunovPlan::inSinglePrecisionNote() const {
    return singlePrecisionWarmupSteps == 0 ? "" : ", the first " + std::to_string(singlePrecisionWarmupSteps) + " of them in single precision";
}

LyapunovPlan LyapunovPlan::from(const LyapunovSettings& settings) {
    if (!settings.isComplete()) throw std::invalid_argument("a measurement of the Lyapunov exponents needs every setting of lyapunov_exponents, and the configuration gives null for one");
    const LyapunovPlan plan = planOf(settings);
    plan.requireUsable();
    return plan;
}

namespace {

/// @return What follows the steps of a measurement that several engines share: that they are shared, and how long the measurement takes in steps because the engines step at the same time; nothing for one.
std::string sharedBetweenEngines(const LyapunovPlan& plan, size_t engines) {
    if (engines <= 1) return "";
    return " in all. They are shared between " + std::to_string(engines) + " engines that step at the same time, so the measurement takes as long as " + std::to_string(plan.solverStepsOn(engines)) +
           " of them in a row";
}

/// @return What follows the steps of a measurement that has some of its warm-up taken in single precision: that those steps are shorter, and that "check_settings" times them too; nothing for one that has none.
std::string stepsInSinglePrecisionNote(const LyapunovPlan& plan) {
    if (plan.singlePrecisionWarmupSteps == 0) return "";
    return ", except the first " + std::to_string(plan.singlePrecisionWarmupSteps) + " of the warm-up, which are taken in single precision and which it times too";
}

} // namespace

std::string announceLyapunov(const LyapunovPlan& plan, size_t engines) {
    std::ostringstream out;
    out << "Measuring " << plan.numExponents << " exponents takes " << plan.solverSteps() << " steps of the solver" << sharedBetweenEngines(plan, engines)
        << ", each as long as a step that \"check_settings\" times" << stepsInSinglePrecisionNote(plan) << ".\n";
    return out.str();
}

std::string announceStartUp(const SimulationConfig& config) {
    const std::string sentence = resource_estimate::startUpSentence({config.startUpSteps(), config.startUpDuration, config.startUpTimeStep}, "lyapunov_exponents.warm_up_time_steps_before_measuring");
    return sentence.empty() ? "" : sentence.substr(1) + "\n";
}

std::string tellingWhileMeasuring(const std::string& progressFile, size_t everyIntervals) {
    if (progressFile.empty()) return "Nothing is printed until they are done.\n";
    return "Its progress is written to " + progressFile + " after every " + std::to_string(everyIntervals) + " intervals, and nothing else is printed until it is done.\n";
}

std::string renderLyapunovRuns(const std::vector<LyapunovResult>& results, const SimulationConfig& config, const std::string& configPath) {
    std::ostringstream out;
    out << "\nLyapunov exponents of the flow in " << configPath << ", from " << results.size() << " runs, per unit of simulated time\n";
    out << noteOfTheReport(several_runs::noteOnTheRuns(config)) << "\n";
    out << tableOverTheRuns(results, config) << notesUnderTheTable(results, config);
    return out.str();
}

std::string renderLyapunov(const LyapunovResult& result, const LyapunovPlan& plan, const SimulationConfig& config, const std::string& configPath) {
    std::ostringstream out;
    out << "Lyapunov exponents of the flow in " << configPath << nameOfTheRun(config) << "\n" << describeConstants(config) << describeState(result, config) << describeRun(result, plan, config)
        << describeEngines(config);
    out << listExponents(result) << describeDimension(result);
    return out.str();
}
