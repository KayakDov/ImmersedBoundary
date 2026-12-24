#ifndef CUDABANDED_TEMPORARYFOLDER_H
#define CUDABANDED_TEMPORARYFOLDER_H

/**
 * @file TemporaryFolder.h
 * @brief A folder in the temporary directory for the files that a test writes.
 */

#include <unistd.h>

#include <cstddef>
#include <filesystem>
#include <string>
#include <system_error>

namespace test_files {

/// @brief A folder in the temporary directory that is emptied when the object is made, and removed with what is in it when the object goes.
class TemporaryFolder {
public:
    /**
     * @param name What the folder's name starts with, so that a folder left behind says which test made it. The number of the process and the number of the
     * folder in the process are added to it, so that neither tests that run side by side nor folders that are alive together share one.
     */
    explicit TemporaryFolder(const std::string& name)
        : path_(std::filesystem::temp_directory_path() / (name + std::to_string(::getpid()) + "_" + std::to_string(nextNumber()))) {
        std::filesystem::remove_all(path_);
        std::filesystem::create_directories(path_);
    }

    /// Removes the folder and what is in it.
    ~TemporaryFolder() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }

    TemporaryFolder(const TemporaryFolder&) = delete;
    TemporaryFolder& operator=(const TemporaryFolder&) = delete;

    /// @return The folder itself.
    const std::filesystem::path& path() const { return path_; }

    /// @return The path of the folder or file `name` inside this one.
    std::filesystem::path inside(const std::string& name) const { return path_ / name; }

private:
    /// @return A number that no other folder of this process has had.
    static size_t nextNumber() {
        static size_t made = 0;
        return made++;
    }

    std::filesystem::path path_;
};

}  // namespace test_files

#endif  // CUDABANDED_TEMPORARYFOLDER_H
