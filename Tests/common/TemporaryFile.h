#ifndef CUDABANDED_TEMPORARYFILE_H
#define CUDABANDED_TEMPORARYFILE_H

/**
 * @file TemporaryFile.h
 * @brief A file in the temporary directory that holds the text that a test gives it.
 */

#include <gtest/gtest.h>

#include <cstdio>
#include <fstream>
#include <string>

namespace test_files {

/// @brief A file in the temporary directory that is removed when the object goes.
class TemporaryFile {
public:
    /// @param name The file's name inside the temporary directory.
    /// @param text What the file holds.
    TemporaryFile(const std::string& name, const std::string& text) : path_(testing::TempDir() + name) {
        std::ofstream file(path_, std::ios::binary);
        file << text;
    }

    /// Removes the file.
    ~TemporaryFile() { std::remove(path_.c_str()); }

    TemporaryFile(const TemporaryFile&) = delete;
    TemporaryFile& operator=(const TemporaryFile&) = delete;

    /// @return The file's path.
    const std::string& path() const { return path_; }

private:
    std::string path_;
};

}  // namespace test_files

#endif  // CUDABANDED_TEMPORARYFILE_H
