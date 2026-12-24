/**
 * @file RunFolder.h
 * @ingroup cfd_solver
 * @brief The folder that a run writes into: output_1 for the first run made in a folder, output_2 for the next, and so on, with a copy of the configuration file that started it.
 */

#ifndef CFDSOLVER_RUNFOLDER_H
#define CFDSOLVER_RUNFOLDER_H

#include <filesystem>
#include <string>

namespace run_folder {

/// @return The name of the folder with this number: "output_1" for 1.
std::string nameOf(int number);

/// @return The largest number among the files and folders in `parent` that are named output_ and a number; 0 if there is none, or if `parent` cannot be read.
int largestNumberIn(const std::filesystem::path& parent);

/**
 * @ingroup cfd_solver
 * @brief Makes the folder of the next run in `parent`: output_<i>, where i is one more than the largest number among the files and folders there that are named output_ and a number,
 * or 1 if there is none. So a folder that was deleted does not give its number to a later run, unless it was the last.
 *
 * The folder is made as a new folder or not at all, and the next number is tried if the number is taken, so two runs started at the same moment in one folder do not share one.
 * @param parent The folder the numbered folders are made in. It is made if it is missing.
 * @return The path of the new, empty folder.
 * @throws std::runtime_error if the folder cannot be made.
 */
std::filesystem::path makeNext(const std::filesystem::path& parent);

/**
 * @ingroup cfd_solver
 * @brief Makes the folder output_<number> in `parent`, for the run that has that place among runs that go at the same time, so that the folder of a run follows its number whichever run began
 * first.
 *
 * If a file or folder of that name is there already, which happens when another program was started in `parent` at the same moment and took the number, the next free number is used, as makeNext()
 * does, so that no two runs share a folder.
 * @param parent The folder the numbered folders are made in. It is made if it is missing.
 * @param number The number that the folder is meant to have, at least 1.
 * @return The path of the new, empty folder.
 * @throws std::runtime_error if the folder cannot be made.
 */
std::filesystem::path makeNumbered(const std::filesystem::path& parent, int number);

/**
 * @ingroup cfd_solver
 * @brief Writes `text` into `folder` as a file called `name`: the configuration file that started the run, exactly as it was read, so that there is no doubt how the files beside it were made.
 * @param folder The run's folder.
 * @param name The name of the configuration file, without its folder.
 * @param text What the configuration file held.
 * @throws std::runtime_error if the copy cannot be written.
 */
void keepCopyOfConfig(const std::filesystem::path& folder, const std::string& name, const std::string& text);

/**
 * @ingroup cfd_solver
 * @brief Removes `folder` if the copy of the configuration file is all that is in it, which is how a run that failed before it began to write leaves its folder. A folder that holds
 * anything else, the files of a run that began, is left as it is.
 * @param folder The run's folder.
 * @param nameOfCopy The name of the copy that keepCopyOfConfig() wrote.
 */
void removeIfTheRunNeverBegan(const std::filesystem::path& folder, const std::string& nameOfCopy);

} // namespace run_folder

#endif //CFDSOLVER_RUNFOLDER_H
