/**
 * @file RunLog.h
 * @ingroup cfd_solver
 * @brief The run's text output: Conv.out, Serie.dat, History.dat and the legacy placeholder files.
 */

#ifndef CFDSOLVER_RUNLOG_H
#define CFDSOLVER_RUNLOG_H

#include <string>

#include "../SimulationConfig.h"
#include "Files.h"

/**
 * @ingroup cfd_solver
 * @brief Owns the run's output directory and the log files in it.
 *
 * Serie.dat and History.dat are appended to, as the original does, so one directory can hold the time series of several runs. Conv.out is
 * replaced at the start of a run, as the original does, unless the configuration asks for it to be appended to. The files that stay empty
 * are created if they are missing and otherwise left as they are.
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

    /// @return Whether Serie.dat and History.dat are being written.
    bool recordsSerie() const { return serie_ != nullptr; }

    /// @brief Appends a line to Serie.dat.
    void appendSerie(double time, double kineticEnergy, double nusselt);

    /// @brief Appends a line to History.dat.
    void appendHistory(double time, double velocityZ, double temperature);

    /// @brief Appends the integration's wall-clock seconds to Cpu.dat. Only a run that asked for Cpu.dat may call it.
    void appendCpuSeconds(double seconds);

    /// @brief Prints to the console and Conv.out, printf style.
    void report(const char* format, ...) const __attribute__((format(printf, 2, 3)));

    /// @brief Prints to the console only, printf style; for the lines the original shows on the screen and never in Conv.out.
    void console(const char* format, ...) const __attribute__((format(printf, 2, 3)));

    /// @brief Prints to Conv.out only, printf style; for the text the original writes to Conv.out and never shows on the screen.
    void reportToFileOnly(const char* format, ...) const __attribute__((format(printf, 2, 3)));

private:
    std::string directory_;
    FilePtr serie_, history_, convOut_, cpu_;
};

#endif //CFDSOLVER_RUNLOG_H
