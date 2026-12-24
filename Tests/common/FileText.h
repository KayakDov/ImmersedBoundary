#ifndef CUDABANDED_FILETEXT_H
#define CUDABANDED_FILETEXT_H

/**
 * @file FileText.h
 * @brief What the tests read out of the files that a program wrote.
 */

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace test_files {

/// @return The text of the file at `path`, byte for byte; empty where the file cannot be opened, so that a test that looks for words in it fails.
inline std::string textOf(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

/// @return The bytes of the file at `path`; none where the file cannot be opened.
inline std::vector<char> bytesOf(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

/// @return The number of lines of the file at `path`; 0 if there is no such file.
inline size_t lineCountOf(const std::filesystem::path& path) {
    const std::string text = textOf(path);
    return (size_t)std::count(text.begin(), text.end(), '\n');
}

}  // namespace test_files

#endif  // CUDABANDED_FILETEXT_H
