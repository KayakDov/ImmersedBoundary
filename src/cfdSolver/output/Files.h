/**
 * @file Files.h
 * @ingroup cfd_solver
 * @brief C file streams that close themselves.
 */

#ifndef CFDSOLVER_FILES_H
#define CFDSOLVER_FILES_H

#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

/// @brief Closes a C file stream.
struct FileCloser {
    /// @brief Closes `file`.
    void operator()(std::FILE* file) const { std::fclose(file); }
};

/// @brief A C file stream that closes when it goes out of scope.
using FilePtr = std::unique_ptr<std::FILE, FileCloser>;

/**
 * @ingroup cfd_solver
 * @brief Opens a file.
 * @param path The file.
 * @param mode fopen mode.
 * @return The open stream.
 * @throws std::runtime_error naming the path if the file cannot be opened.
 */
inline FilePtr openFile(const std::string& path, const char* mode) {
    FilePtr file(std::fopen(path.c_str(), mode));
    if (!file) throw std::runtime_error("cfdSolver: could not open " + path);
    return file;
}

#endif //CFDSOLVER_FILES_H
