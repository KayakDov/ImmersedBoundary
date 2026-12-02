/**
 * @file MachineResources.cu
 * @ingroup cfd_solver
 * @brief Implementation of readMachineResources.
 */

#include "MachineResources.h"

#include <cuda_runtime.h>

#include <filesystem>
#include <fstream>
#include <limits>
#include <set>

namespace resource_estimate {

namespace {

/// @return The folder, or the nearest folder above it that exists, which is where the disk that will hold the output is.
std::filesystem::path nearestExistingFolder(const std::filesystem::path& folder) {
    std::error_code problem;
    std::filesystem::path candidate = std::filesystem::absolute(folder, problem);
    if (problem) return folder;
    while (!candidate.empty() && !std::filesystem::exists(candidate, problem)) {
        const std::filesystem::path parent = candidate.parent_path();
        if (parent == candidate) break;
        candidate = parent;
    }
    return candidate;
}

/// @return The computer memory that Linux says is available, which is what a program can take without pushing other programs out; nothing where the system does not say.
std::optional<uint64_t> availableHostBytes() {
    std::ifstream memory("/proc/meminfo");
    std::string label;
    while (memory >> label) {
        if (label == "MemAvailable:") {
            uint64_t kibibytes = 0;
            if (memory >> kibibytes) return kibibytes * 1024;
            return std::nullopt;
        }
        memory.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    return std::nullopt;
}

/**
 * @brief Asks each wanted GPU that exists for its memory.
 * @param wanted The indices of the GPUs to ask about.
 * @param count Receives how many GPUs the computer has, 0 if CUDA cannot say.
 * @return The memory of each wanted GPU that exists and answered, by index.
 */
std::vector<GpuMemory> gpuMemory(const std::set<int>& wanted, int& count) {
    std::vector<GpuMemory> found;
    count = countGpus();
    if (count == 0) return found;
    int previous = 0;
    const bool knowsPrevious = cudaGetDevice(&previous) == cudaSuccess;
    for (int device : wanted) {
        if (device < 0 || device >= count) continue;
        size_t freeBytes = 0, totalBytes = 0;
        if (cudaSetDevice(device) != cudaSuccess || cudaMemGetInfo(&freeBytes, &totalBytes) != cudaSuccess) {
            cudaGetLastError();
            continue;
        }
        cudaDeviceProp properties;
        const std::string name = cudaGetDeviceProperties(&properties, device) == cudaSuccess ? properties.name : "";
        found.push_back({device, name, (uint64_t)freeBytes, (uint64_t)totalBytes});
    }
    if (knowsPrevious) cudaSetDevice(previous);
    return found;
}

/// @return Whether the GPUs that hold fields can read each other's memory, if this computer has all of them; unknown otherwise.
std::optional<bool> peerAccessOf(const SimulationConfig& config, int gpuCount) {
    const std::set<int> gpus = config.fieldDevices();
    if (gpus.empty() || *gpus.rbegin() >= gpuCount || *gpus.begin() < 0) return std::nullopt;
    return gpusCanReadEachOther(gpus);
}

} // namespace

int countGpus() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return count;
}

bool gpusCanReadEachOther(const std::set<int>& gpus) {
    for (int user : gpus)
        for (int owner : gpus) {
            int possible = 0;
            if (user != owner && (cudaDeviceCanAccessPeer(&possible, user, owner) != cudaSuccess || !possible)) {
                cudaGetLastError();
                return false;
            }
        }
    return true;
}

MachineResources readMachineResources(const SimulationConfig& config) {
    MachineResources machine{0, {}, availableHostBytes(), "", std::nullopt};
    machine.gpus = gpuMemory(config.fieldDevices(), machine.gpuCount);
    machine.gpusReadEachOther = peerAccessOf(config, machine.gpuCount);
    const std::filesystem::path folder = nearestExistingFolder(config.outputDirectory).lexically_normal();
    machine.diskFolder = folder.has_filename() ? folder.string() : folder.parent_path().string();
    if (machine.diskFolder.empty()) machine.diskFolder = folder.string();
    std::error_code problem;
    const std::filesystem::space_info space = std::filesystem::space(folder, problem);
    if (!problem) machine.diskFreeBytes = (uint64_t)space.available;
    return machine;
}

} // namespace resource_estimate
