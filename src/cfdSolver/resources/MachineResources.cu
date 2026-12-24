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

/// @return The name of the GPU, or nothing if the GPU does not say.
std::string nameOfGpu(int device) {
    cudaDeviceProp properties;
    return cudaGetDeviceProperties(&properties, device) == cudaSuccess ? properties.name : "";
}

/// @return The memory of the GPU, with its name, if the GPU answers; nothing if it does not. Leaves the calling thread on that GPU.
std::optional<GpuMemory> memoryOfGpu(int device) {
    size_t freeBytes = 0, totalBytes = 0;
    if (cudaSetDevice(device) != cudaSuccess || cudaMemGetInfo(&freeBytes, &totalBytes) != cudaSuccess) {
        cudaGetLastError();
        return std::nullopt;
    }
    return GpuMemory{device, nameOfGpu(device), (uint64_t)freeBytes, (uint64_t)totalBytes};
}

/// @brief Puts the calling thread back on the GPU that it was on when this was made, once the thread has finished asking the other GPUs.
class BackOnTheSameGpu {
public:
    /// @brief Remembers the GPU that the calling thread is on now.
    BackOnTheSameGpu() : knowsPrevious_(cudaGetDevice(&previous_) == cudaSuccess) {}

    /// @brief A guard is not copied, because only one guard may put the thread back.
    BackOnTheSameGpu(const BackOnTheSameGpu&) = delete;

    /// @brief A guard is not assigned, because only one guard may put the thread back.
    BackOnTheSameGpu& operator=(const BackOnTheSameGpu&) = delete;

    /// @brief Switches the calling thread back to the GPU that it was on.
    ~BackOnTheSameGpu() { if (knowsPrevious_) cudaSetDevice(previous_); }

private:
    int previous_ = 0;
    bool knowsPrevious_;
};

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
    const BackOnTheSameGpu backOnTheSameGpu;
    for (int device : wanted) {
        const std::optional<GpuMemory> memory = device >= 0 && device < count ? memoryOfGpu(device) : std::nullopt;
        if (memory) found.push_back(*memory);
    }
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
