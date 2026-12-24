/**
 * @file RunLog.h
 * @ingroup cfd_solver
 * @brief The run's text output: Conv.out, Serie.dat, History.dat and the legacy placeholder files.
 */

#ifndef CFDSOLVER_RUNLOG_H
#define CFDSOLVER_RUNLOG_H

#include <cstdint>
#include <string>
#include <vector>

#include "../config/SimulationConfig.h"
#include "Files.h"

/**
 * @ingroup cfd_solver
 * @brief Owns the run's output directory and the log files in it.
 *
 * The program gives every run a folder of its own, so every file here is new. Opened as the original opens them, Serie.dat and History.dat are appended to, as are
 * the History files of the extra probes, History_extra_1.dat and on, which the original does not have; so a folder that already holds the series of an earlier run, which
 * a test can give a run, goes on with them. Conv.out is replaced at the start of a run, as the original does. The files that stay empty are created if they are missing
 * and otherwise left as they are.
 * Every line is flushed as written.
 */
class RunLog {
public:
    /**
     * @brief Creates the output directory, opens the log files and writes Conv.out's parameter header.
     * @param config Supplies the directory, the grid and the physical parameters.
     * @throws std::runtime_error if the directory or a file cannot be created.
     */
    explicit RunLog(const SimulationConfig& config);

    /// @return The path of a file in the output directory.
    std::string path(const char* filename) const;

    /// @brief The most bytes a line of Serie.dat, History.dat or a History file of an extra probe takes: three numbers that "%.15g" writes in at most 22 characters each, two spaces and the line break.
    static constexpr uint64_t kLargestSerieLineBytes = 3 * 22 + 2 + 1;

    /// @brief The most bytes the line that Cpu.dat gains takes: a number that "%.9g" writes in at most 15 characters, a digit and a point and eight more digits and "e+308", and the line break.
    static constexpr uint64_t kLargestCpuLineBytes = 1 + 1 + 8 + 5 + 1;

    /// @return Whether Serie.dat and History.dat are being written, and the History files of the extra probes with them.
    bool recordsSerie() const { return serie_ != nullptr; }

    /**
     * @param probe An extra probe, counting from 0.
     * @return The name of its History file: History_extra_1.dat for the first, History_extra_2.dat for the second, and so on.
     */
    static std::string extraHistoryFileName(size_t probe);

    /// @brief Appends a line to Serie.dat.
    void appendSerie(double time, double kineticEnergy, double nusselt);

    /// @brief Appends a line to History.dat.
    void appendHistory(double time, double velocityZ, double temperature);

    /**
     * @brief Appends a line to the History file of an extra probe, in the form of a line of History.dat.
     * @param probe The extra probe, counting from 0; there must be one, which a run that records the series with that many extra probes has.
     * @param time The clock.
     * @param velocityZ The z velocity at the probe.
     * @param temperature The temperature deviation at the probe.
     * @throws std::out_of_range if the run has no such extra probe.
     */
    void appendExtraHistory(size_t probe, double time, double velocityZ, double temperature);

    /// @brief Appends the integration's wall-clock seconds to Cpu.dat. Only a run that asked for Cpu.dat may call it.
    void appendCpuSeconds(double seconds);

    /// @brief Prints to the console and Conv.out, printf style.
    void report(const char* format, ...) const __attribute__((format(printf, 2, 3)));

    /// @brief Prints to the console only, printf style; for the lines the original shows on the screen and never in Conv.out.
    void console(const char* format, ...) const __attribute__((format(printf, 2, 3)));

    /// @brief Prints to Conv.out only, printf style; for the text the original writes to Conv.out and never shows on the screen.
    void reportToFileOnly(const char* format, ...) const __attribute__((format(printf, 2, 3)));

private:
    /// @brief Opens Serie.dat, History.dat and the history file of each extra probe, for appending.
    void openSerieAndHistory(const SimulationConfig& config);

    /// @brief Opens Conv.out for writing and writes its first line, the grid and the numbers that define the run.
    void openConvOut(const SimulationConfig& config);

    /// @brief Opens, for appending, the files that the original makes and this program leaves empty.
    void openLegacyFiles(const SimulationConfig& config);

    std::string directory_;
    FilePtr serie_, history_, convOut_, cpu_;
    std::vector<FilePtr> extraHistory_; ///< One file for each extra history probe, opened with History.dat; none if the series is not recorded.
};

#endif //CFDSOLVER_RUNLOG_H
