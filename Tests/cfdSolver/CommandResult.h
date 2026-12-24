#ifndef CFDSOLVER_TESTS_COMMANDRESULT_H
#define CFDSOLVER_TESTS_COMMANDRESULT_H

/**
 * @file CommandResult.h
 * @brief What a request to cfdSolver printed and returned, as the tests of its commands and of the files it runs read it.
 */

#include <filesystem>
#include <string>

#include "FileActions.h"
#include "common/CapturedStreams.h"

namespace cfd_commands {

/// @brief What a request to cfdSolver printed and returned.
struct CommandResult {
    int status = 0;  ///< The status the request returned.
    std::string out; ///< What it wrote to standard output.
    std::string err; ///< What it wrote to standard error.
};

/**
 * @param path The configuration file.
 * @param whereTheRunFolderWouldGo The folder the program is run from; a run would make its numbered folder there.
 * @return What `cfdSolver` prints and returns when it is given the configuration file at `path` and nothing else.
 */
inline CommandResult runFile(const std::string& path, const std::filesystem::path& whereTheRunFolderWouldGo) {
    test_streams::CapturedStdout out;
    test_streams::CapturedStderr err;
    const int status = carryOutWhatTheFileSays(path, whereTheRunFolderWouldGo.string());
    return CommandResult{status, out.finish(), err.finish()};
}

}  // namespace cfd_commands

#endif  // CFDSOLVER_TESTS_COMMANDRESULT_H
