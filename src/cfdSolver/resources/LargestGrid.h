/**
 * @file LargestGrid.h
 * @ingroup cfd_solver
 * @brief The largest grid that a computer's GPUs can hold for a run, found from the same memory estimate that "check" prints.
 *
 * A file that says "find_largest_grid" (program.what_to_do_with_this_file) gets this: the file's grid is scaled, keeping the proportions of its three
 * numbers, until the estimate of ResourceEstimate.h no longer fits the free memory of the GPUs the file names. The precision, the placement of the fields
 * on the GPUs and every other setting are the file's own.
 */

#ifndef CFDSOLVER_LARGESTGRID_H
#define CFDSOLVER_LARGESTGRID_H

#include <string>

#include "MachineResources.h"
#include "ResourceEstimate.h"
#include "src/cfdSolver/config/SimulationConfig.h"

namespace resource_estimate {

/**
 * @ingroup cfd_solver
 * @brief What limits a grid.
 */
enum class GridLimit {
    GpuMemory,       ///< The free memory of one GPU.
    ComputerMemory,  ///< The memory of the computer, which a checkpoint needs at once.
    CeilingOfSearch  ///< Neither: the search stopped at the largest grid it tries.
};

/**
 * @ingroup cfd_solver
 * @brief The answer.
 */
struct LargestGrid {
    bool answered = false;          ///< False when this computer cannot say: it lacks a GPU that the file names, or did not report its memory.
    std::string whyNot;             ///< When `answered` is false, what to do about it.
    bool anyFits = false;           ///< Whether even the smallest grid, 2 x 2 x 2, fits.
    XYZ<int> intervals = XYZ<int>::fill(0); ///< The largest grid that fits, with the proportions of the file's.
    GridLimit limit = GridLimit::GpuMemory; ///< What stops the next larger grid.
    int limitingGpu = -1;           ///< The GPU that stops it, when `limit` is GpuMemory.
    uint64_t bytesOnLimitingGpu = 0; ///< What the largest grid holds on that GPU.
    uint64_t freeBytesOnLimitingGpu = 0; ///< What that GPU has free.
};

/// The share of a GPU's free memory that a run may use: the rest is left for CUDA's own memory, which the estimate does not count. "check" warns at the same point.
constexpr uint64_t kUsableTenths = 9;

/**
 * @param estimate What a run needs.
 * @param machine What this computer has.
 * @return Whether every GPU of the estimate has room for what it holds, with a tenth of its free memory to spare, and the computer's memory suffices where it is known.
 */
bool fitsWithSpare(const Estimate& estimate, const MachineResources& machine);

/**
 * @param config A run's configuration.
 * @param longestAxis How many intervals the longest of the three axes of the file's grid is to have.
 * @return The grid of that size with the proportions of the file's, no axis having fewer than 2 intervals.
 */
XYZ<int> scaledGrid(const SimulationConfig& config, int longestAxis);

/**
 * @brief Finds the largest grid that fits.
 * @param config A configuration that loadConfig() has accepted; its grid gives the proportions, and everything else is used as it is.
 * @param machine What this computer has, from readMachineResources().
 * @return The answer. Nothing runs and nothing is allocated.
 */
LargestGrid largestGridThatFits(const SimulationConfig& config, const MachineResources& machine);

/**
 * @brief Writes the answer as the text that a file that says "find_largest_grid" prints.
 * @param config The configuration the answer was found for.
 * @param machine What this computer has.
 * @return The text, ending in a newline.
 */
std::string renderLargestGrid(const SimulationConfig& config, const MachineResources& machine);

} // namespace resource_estimate

#endif //CFDSOLVER_LARGESTGRID_H
