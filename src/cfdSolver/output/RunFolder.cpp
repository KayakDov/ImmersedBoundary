/**
 * @file RunFolder.cpp
 * @ingroup cfd_solver
 * @brief Implementation of the run folder functions.
 */

#include "RunFolder.h"

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <system_error>

namespace run_folder {

namespace {

/// @brief What the name of every run folder begins with.
const std::string kPrefix = "output_";

/// @return The number in `name` if it is "output_" and then digits and nothing else, which the largest of can be taken; otherwise 0.
int numberIn(const std::string& name) {
    const bool isOutputAndThenSomething = name.size() > kPrefix.size() && name.compare(0, kPrefix.size(), kPrefix) == 0;
    const std::string digits = isOutputAndThenSomething ? name.substr(kPrefix.size()) : "";
    const bool isANumber = !digits.empty() && digits.size() <= 9 && digits.find_first_not_of("0123456789") == std::string::npos;
    return isANumber ? std::stoi(digits) : 0;
}

/// @return How many entries `folder` has that are not called `name`; 1 if it cannot be read through, so that a folder that may hold something is not taken for an empty one.
size_t entriesOtherThan(const std::filesystem::path& folder, const std::string& name) {
    size_t others = 0;
    std::error_code problem;
    for (std::filesystem::directory_iterator entry(folder, problem), end; !problem && entry != end; entry.increment(problem))
        if (entry->path().filename().string() != name) ++others;
    return problem ? 1 : others;
}

/// @brief Makes `folder` if it is not there yet.
/// @return Whether this call made it; false if it was there already.
/// @throws std::runtime_error if it is not there and cannot be made.
bool makeIfNew(const std::filesystem::path& folder) {
    std::error_code problem;
    const bool made = std::filesystem::create_directory(folder, problem);
    if (problem) throw std::runtime_error("cfdSolver: could not make the folder " + folder.string() + " for this run: " + problem.message());
    return made;
}

/// @brief Makes `parent`, and the folders that it is in, if they are not there yet.
/// @throws std::runtime_error if it is not there and cannot be made.
void makeTheParent(const std::filesystem::path& parent) {
    std::error_code problem;
    std::filesystem::create_directories(parent, problem);
    if (problem) throw std::runtime_error("cfdSolver: could not make the folder " + parent.string() + ": " + problem.message());
}

} // namespace

std::string nameOf(int number) { return kPrefix + std::to_string(number); }

int largestNumberIn(const std::filesystem::path& parent) {
    int largest = 0;
    std::error_code problem;
    for (std::filesystem::directory_iterator entry(parent, problem), end; !problem && entry != end; entry.increment(problem))
        largest = std::max(largest, numberIn(entry->path().filename().string()));
    return largest;
}

std::filesystem::path makeNext(const std::filesystem::path& parent) {
    makeTheParent(parent);
    for (int number = largestNumberIn(parent) + 1;; ++number) {
        const std::filesystem::path folder = parent / nameOf(number);
        if (makeIfNew(folder)) return folder;
    }
}

std::filesystem::path makeNumbered(const std::filesystem::path& parent, int number) {
    makeTheParent(parent);
    const std::filesystem::path folder = parent / nameOf(number);
    return makeIfNew(folder) ? folder : makeNext(parent);
}

void keepCopyOfConfig(const std::filesystem::path& folder, const std::string& name, const std::string& text) {
    const std::filesystem::path copy = folder / name;
    std::ofstream out(copy, std::ios::binary);
    out << text;
    out.close();
    if (!out) throw std::runtime_error("cfdSolver: could not write the copy of the configuration file, " + copy.string());
}

void removeIfTheRunNeverBegan(const std::filesystem::path& folder, const std::string& nameOfCopy) {
    std::error_code ignored;
    if (entriesOtherThan(folder, nameOfCopy) == 0) std::filesystem::remove_all(folder, ignored);
}

} // namespace run_folder
