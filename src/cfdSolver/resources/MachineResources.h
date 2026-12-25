/**
 * @file MachineResources.h
 * @ingroup cfd_solver
 * @brief What the computer that runs the program has free: GPU memory, computer memory and disk space.
 */

#ifndef CFDSOLVER_MACHINERESOURCES_H
#define CFDSOLVER_MACHINERESOURCES_H

#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "src/cfdSolver/config/SimulationConfig.h"

namespace resource_estimate {

/**
 * @ingroup cfd_solver
 * @brief The memory of one GPU, as the CUDA runtime reports it.
 */
struct GpuMemory {
    int device;          ///< The GPU's index, numbered as nvidia-smi numbers them.
    std::string name;    ///< The GPU's name; empty if the runtime did not give one.
    uint64_t freeBytes;  ///< What no process is using, now. The memory CUDA keeps for its own context on this GPU is already taken out.
    uint64_t totalBytes; ///< All of the GPU's memory.
};

/**
 * @ingroup cfd_solver
 * @brief What this computer has that a run could use up.
 *
 * Some of it may be unknown: only Linux tells how much computer memory is available. A computer that has no GPU that CUDA can use is not described here: asking it for its GPUs throws.
 */
struct MachineResources {
    int gpuCount;                                  ///< How many CUDA GPUs this computer has; a computer that was asked has at least 1, so only a machine that is made by hand has 0.
    std::vector<GpuMemory> gpus;                   ///< The memory of the GPUs that the configuration uses and this computer has, by index.
    std::optional<uint64_t> hostAvailableBytes;    ///< Computer memory that a program can use without pushing others out; unknown if the system does not say.
    std::string diskFolder;                        ///< The folder whose disk was measured: the output directory, or the nearest folder above it that exists.
    std::optional<uint64_t> diskFreeBytes;         ///< Free space on that disk for a program that is not a superuser; unknown if the system does not say.
    std::optional<bool> gpusReadEachOther = std::nullopt; ///< Whether every GPU the configuration uses can read the memory of every other; unknown if this computer lacks one of them.

    /// @return What this computer reports for the GPU numbered `device`, or nullptr if it reports nothing for it.
    const GpuMemory* gpuNumbered(int device) const {
        for (const GpuMemory& gpu : gpus)
            if (gpu.device == device) return &gpu;
        return nullptr;
    }
};

/**
 * @brief Asks how many CUDA GPUs this computer has.
 *
 * Sets nothing up on any GPU, and leaves the GPU that the calling thread uses as it was.
 * @return The number of GPUs, which the CUDA_VISIBLE_DEVICES environment variable limits; at least 1.
 * @throws std::runtime_error If the computer has no GPU that CUDA can use, with a message that says so.
 */
int countGpus();

/**
 * @brief Asks whether each of the GPUs can read the memory of each of the others (peer access).
 *
 * Needs the GPUs to exist; changes nothing on any of them.
 * @param gpus The indices of the GPUs.
 * @return Whether every one can read every other; true for fewer than two GPUs.
 */
bool gpusCanReadEachOther(const std::set<int>& gpus);

/**
 * @brief Asks this computer what it has.
 *
 * Starts no kernel and allocates nothing on a GPU, although asking a GPU for its memory makes CUDA set the GPU up, which takes a moment.
 * Whatever GPU the calling thread was using stays the one it uses. A question about the computer's memory or its disk that the system does not answer leaves its part empty.
 * @param config Names the GPUs and the output directory to ask about.
 * @return What was found.
 * @throws std::runtime_error If the computer has no GPU that CUDA can use, or a GPU that the configuration names does not say how much memory it has.
 */
MachineResources readMachineResources(const SimulationConfig& config);

} // namespace resource_estimate

#endif //CFDSOLVER_MACHINERESOURCES_H
