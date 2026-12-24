#ifndef CFDSOLVER_TESTS_FINISHEDRUN_H
#define CFDSOLVER_TESTS_FINISHEDRUN_H

/**
 * @file FinishedRun.h
 * @brief What a run of the solver printed and left, as the tests of whole runs read it, and the rows of its Serie.dat.
 */

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "common/CapturedStreams.h"
#include "common/FileText.h"

namespace cfd_runs {

/// @brief What a finished run printed and left.
struct FinishedRun {
    std::string terminal;         ///< Everything the run printed to the terminal.
    std::filesystem::path folder; ///< The folder the run's files are in.
    std::string convOut;          ///< The text of Conv.out.

    /// @return The checkpoint the run wrote.
    std::filesystem::path checkpoint() const { return folder / "checkpoint.cfdc"; }

    /// @return Whether the run left a file called `name`.
    bool left(const std::string& name) const { return std::filesystem::exists(folder / name); }

    /// @return The size in bytes of the file called `name`; 0 if it does not exist.
    uintmax_t sizeOf(const std::string& name) const { return left(name) ? std::filesystem::file_size(folder / name) : 0; }

    /// @return The number of lines of the file called `name`; 0 if it does not exist.
    int linesOf(const std::string& name) const { return (int)test_files::lineCountOf(folder / name); }
};

/**
 * @param folder The folder the run's files go into.
 * @param start Starts the run.
 * @return What the run printed to the terminal, and where its files are.
 * @throws whatever `start` throws, after the terminal's text has been taken back from the capture.
 */
inline FinishedRun capturedRun(const std::filesystem::path& folder, const std::function<void()>& start) {
    FinishedRun run;
    run.folder = folder;
    run.terminal = test_streams::printedBy(start);
    run.convOut = test_files::textOf(folder / "Conv.out");
    return run;
}

/// @brief One row of Serie.dat: the time as the run wrote it, the kinetic energy and the Nusselt number.
struct SerieRow {
    std::string time;
    double kineticEnergy;
    double nusselt;
};

/// @return The rows of Serie.dat in `run`'s folder.
inline std::vector<SerieRow> serieOf(const FinishedRun& run) {
    std::vector<SerieRow> rows;
    std::ifstream in(run.folder / "Serie.dat");
    SerieRow row;
    while (in >> row.time >> row.kineticEnergy >> row.nusselt) rows.push_back(row);
    return rows;
}

}  // namespace cfd_runs

#endif  // CFDSOLVER_TESTS_FINISHEDRUN_H
