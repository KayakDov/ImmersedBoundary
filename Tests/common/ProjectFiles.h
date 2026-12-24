#ifndef CUDABANDED_PROJECTFILES_H
#define CUDABANDED_PROJECTFILES_H

/**
 * @file ProjectFiles.h
 * @brief Where the files of the project are, as the tests that read them find them.
 */

#include <filesystem>
#include <string>

namespace test_project {

/// @return The folder that holds the whole project, found from the place of this header, which is two folders below it.
inline std::filesystem::path projectRoot() { return (std::filesystem::path(__FILE__).parent_path() / ".." / "..").lexically_normal(); }

/// @return The path of a file of the project, given from the project root.
inline std::string projectFilePath(const std::string& fromTheProjectRoot) { return (projectRoot() / fromTheProjectRoot).lexically_normal().string(); }

}  // namespace test_project

#endif  // CUDABANDED_PROJECTFILES_H
