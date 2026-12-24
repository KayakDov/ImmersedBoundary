#ifndef CUDABANDED_RECORDEDSERIES_H
#define CUDABANDED_RECORDEDSERIES_H

/**
 * @file RecordedSeries.h
 * @brief Signals recorded in a text file, read quickly from a start time on.
 */

#include <cstddef>
#include <string>
#include <vector>

/**
 * @brief The rows of a text file of numbers whose first number is the time, from a start time on.
 *
 * Each row holds the time and then one number for every recorded signal, separated by blanks, the way a Fortran program writes
 * History.dat and Serie.dat. A line that is blank, or that begins with # or !, is skipped.
 *
 * The file is scanned once. The rows before the start time cost only the reading of their time; the rows from there on are parsed
 * whole. A program that is restarted appends to the same file, so the clock may go back. When it does, the later rows replace the
 * earlier rows from that time on, as a restarted run replaces the part of the earlier run that it repeats, and the restart is
 * recorded in restarts() so that nothing happens silently.
 *
 * Everything lives on the host. A recording holds one orbit of the system and nothing else, so it is analysed by the estimators
 * that find their neighbours inside the data (see SeriesAnalyzer), and not as a TimeSequence.
 */
class RecordedSeries {
public:
    /// @brief A place in the file where the clock did not move forward.
    struct Restart {
        double reached;     ///< The time of the row before.
        double returnedTo;  ///< The time of the row that came instead, which is not later than `reached`.
    };

    /**
     * @param path The file to read.
     * @param startTime The first row to keep is the first whose time is at least this.
     * @return The rows from there to the end of the file.
     * @throws std::runtime_error if the file cannot be opened, a kept row holds something that is not a finite number, the kept
     *         rows do not all hold the same count of numbers, or fewer than two rows are left.
     */
    static RecordedSeries fromFile(const std::string& path, double startTime);

    /**
     * @param times The times, increasing.
     * @param signals One vector per signal, each as long as `times`.
     * @return A series that holds them.
     * @throws std::invalid_argument if the lengths differ, there are fewer than two rows, or the times do not increase.
     */
    static RecordedSeries fromColumns(std::vector<double> times, std::vector<std::vector<double>> signals);

    /// @return The number of rows.
    size_t rows() const { return times_.size(); }

    /// @return The number of signals, which are the numbers of a row after its time.
    size_t signalCount() const { return signals_.size(); }

    /// @return The times of the rows.
    const std::vector<double>& times() const { return times_; }

    /// @param index Which signal, counted from 0.
    /// @return The values of that signal, one for each row.
    const std::vector<double>& signal(size_t index) const { return signals_.at(index); }

    /// @return The places where the clock of the file went back, in the order of the file.
    const std::vector<Restart>& restarts() const { return restarts_; }

    /// @return The usual time between one row and the next: the median of the differences.
    double step() const;

    /// @return The largest difference between one time step and step(), as a fraction of step().
    double largestStepDeviation() const;

    /**
     * @param relativeTolerance How far a time step may differ from step(), as a fraction of it, and still count as even.
     * @return The longest stretch of rows in which every time step is even; the whole series when all of them are.
     */
    RecordedSeries longestEvenStretch(double relativeTolerance) const;

    /**
     * @param first The first row to keep.
     * @param last One past the last row to keep.
     * @return The rows from `first` up to but not including `last`.
     * @throws std::invalid_argument if the range is not inside the series or holds fewer than two rows.
     */
    RecordedSeries slice(size_t first, size_t last) const;

private:
    /// @brief Holds rows that have been checked: the times, the signals at those times, and where the series restarts.
    RecordedSeries(std::vector<double> times, std::vector<std::vector<double>> signals, std::vector<Restart> restarts);

    std::vector<double> times_;
    std::vector<std::vector<double>> signals_;
    std::vector<Restart> restarts_;
};

#endif //CUDABANDED_RECORDEDSERIES_H
