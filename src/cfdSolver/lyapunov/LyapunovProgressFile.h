/**
 * @file LyapunovProgressFile.h
 * @ingroup cfd_solver
 * @brief Lyapunov.dat: what a measurement of the Lyapunov exponents writes while it goes, so that a measurement of days can be read before it is done. Nothing here needs a GPU.
 *
 * The file is text. Its first lines begin with "#" and say what the measurement is and what the columns are; every other line is one report of the measurement, in columns that are
 * separated by spaces: the stage ("warm_up", "measuring" or "done"), the steps that the unperturbed path has taken, the flow time that they come to, the intervals done, the seconds
 * since the measurement began, the exponents that the intervals done give, and their Kaplan-Yorke dimension. During the warm-up nothing is measured, and the exponents and the
 * dimension are "nan". Each line is flushed as it is written, so that another program can read the file at any moment.
 */

#ifndef CFDSOLVER_LYAPUNOVPROGRESSFILE_H
#define CFDSOLVER_LYAPUNOVPROGRESSFILE_H

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "CfdLyapunov.h"
#include "LyapunovPlan.h"

namespace lyapunov_progress {

/// @brief The name of the file in the folder of a measurement.
constexpr const char* kFileName = "Lyapunov.dat";

/// @brief What one line of the file says.
struct Report {
    const char* stage;            ///< "warm_up", "measuring" or "done".
    size_t steps;                 ///< The steps that the unperturbed path has taken: the warm-up steps so far, and then the warm-up and the steps of the intervals done.
    double flowTime;              ///< The time that those steps come to: steps times the time step of the solver.
    size_t intervalsDone;         ///< The intervals of the measurement that are done; 0 during the warm-up.
    double seconds;               ///< The seconds since the measurement began.
    std::vector<double> exponents; ///< What the intervals done give, one for each exponent that the plan asks for; empty during the warm-up.
    double dimension;             ///< The Kaplan-Yorke dimension of the exponents; not used during the warm-up.
};

/// @brief The stages of a measurement, in the order that it goes through them.
constexpr const char* kWarmUp = "warm_up";     ///< The unperturbed path is taking its warm-up steps; nothing is measured.
constexpr const char* kMeasuring = "measuring"; ///< The intervals are being measured.
constexpr const char* kDone = "done";           ///< The measurement is over, and the line holds all of it.

/**
 * @param plan What the measurement measures.
 * @param timeStep The time that one step of the solver takes.
 * @param everyIntervals The intervals between the lines of the measurement, and the intervals that the steps between the lines of the warm-up are as many as.
 * @param runDescription The line that says which run this is and what it starts from, as several_runs::headerOf() says it, without its line ends; empty for the one run of a file.
 * @return The lines at the top of the file, each ending in a line end: what the measurement is, what a line says, and what the stages mean.
 */
std::string commentLines(const LyapunovPlan& plan, double timeStep, size_t everyIntervals, const std::string& runDescription);

/// @return The line of the column names, which begins with "#" like the other lines at the top, for a measurement of `numExponents` exponents; no line end.
std::string columnNames(size_t numExponents);

/// @return One line of the file for `report`, with `numExponents` columns of exponents, which are "nan" where `report` has none; no line end.
std::string lineOf(const Report& report, size_t numExponents);

/**
 * @param plan What the measurement measures.
 * @param everyIntervals The intervals between the lines, at least 1.
 * @return How many lines the file has at most: one after each stretch of the warm-up, which is as many steps as everyIntervals intervals take, the last stretch a shorter one if the warm-up
 * is no multiple of it (the steps taken in single precision and the others each end a stretch of their own); one after every everyIntervals intervals of the measurement; and the last line.
 * Not the lines at the top.
 * @throws std::invalid_argument if everyIntervals or the steps of an interval is 0.
 */
size_t linesOfTheFile(const LyapunovPlan& plan, size_t everyIntervals);

/**
 * @param plan What the measurement measures.
 * @param everyIntervals The intervals between the lines, at least 1.
 * @return The most bytes that the file takes: a generous allowance for the lines at the top, and for every line the most that its columns can take.
 * @throws std::invalid_argument as linesOfTheFile().
 */
uint64_t largestFileBytes(const LyapunovPlan& plan, size_t everyIntervals);

/**
 * @brief The file of one measurement, written as the measurement goes.
 *
 * The file is made when its first line is written, not before, so that a measurement that fails before it has taken a step leaves nothing in its folder but what was there. If a line
 * cannot be written after that, which a full disk does, the one that cannot is the last that is tried: the program says so on stderr, once, and the measurement goes on and prints
 * its result when it is done.
 */
class ProgressFile {
public:
    /**
     * @param path The file; its folder must exist when the first line is written.
     * @param plan What the measurement measures.
     * @param timeStep The time that one step of the solver takes.
     * @param everyIntervals The intervals between the lines, at least 1.
     * @param runDescription The line that says which run this is; empty for the one run of a file.
     * @throws std::invalid_argument if everyIntervals is 0.
     */
    ProgressFile(std::filesystem::path path, const LyapunovPlan& plan, double timeStep, size_t everyIntervals, std::string runDescription);

    /// @brief Writes the line of the warm-up after `steps` warm-up steps.
    void warmedUp(size_t steps);

    /// @brief Writes the line of the measurement after `intervalsDone` intervals, which give `exponents` and the Kaplan-Yorke dimension `dimension`.
    void measured(size_t intervalsDone, const std::vector<double>& exponents, double dimension);

    /// @brief Writes the last line, which holds what the whole measurement found after the intervals that it took, and after it a line that says which exponents did not settle, if some did not.
    void finished(const LyapunovResult& result);

    /// @return What a measurement is to tell this file: the lines of the warm-up and of the measurement, every `everyIntervals` intervals. It refers to this file, which must outlast the measurement.
    LyapunovProgress listener();

private:
    /// @return The seconds since this was made.
    double secondsSinceTheStart() const;

    /// @brief Writes `report` as a line, making the file and its top lines first if this is the first line.
    void write(const Report& report);

    /// @brief Writes `line` as a line of its own, making the file and its top lines first if this is the first line.
    void writeLine(const std::string& line);

    /// @brief Makes the file and writes the lines at its top.
    /// @throws std::runtime_error if the file cannot be made.
    void open();

    /// @brief Says on stderr, the first time it is called, that the file can no longer be written, and stops the writing.
    void noteThatItCannotBeWritten();

    std::filesystem::path path_;                       ///< The file.
    LyapunovPlan plan_;                                ///< What the measurement measures.
    double timeStep_;                                  ///< The time that one step takes.
    size_t everyIntervals_;                            ///< The intervals between the lines.
    std::string runDescription_;                       ///< Which run this is.
    std::chrono::steady_clock::time_point begun_;      ///< When this was made, which is when the measurement begins.
    std::ofstream out_;                                ///< The file, once it is open.
    bool givenUp_ = false;                             ///< Whether a line could not be written.
};

} // namespace lyapunov_progress

#endif //CFDSOLVER_LYAPUNOVPROGRESSFILE_H
