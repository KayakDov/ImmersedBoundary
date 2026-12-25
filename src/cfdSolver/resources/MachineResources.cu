/**
 * @file MachineResources.cu
 * @ingroup cfd_solver
 * @brief Implementation of readMachineResources, which is where the solver asks the computer what it has.
 *
 * The GPUs are asked about through GpuSystem, which leaves the calling thread on the GPU that it was using, and which ends the program if CUDA refuses to answer.
 */

#include "MachineResources.h"

#include <filesystem>
#include <fstream>
#include <limits>
#include <set>

#include "deviceArrays/headers/Support/GpuSystem.h"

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

/// @return The memory of the GPU, with its name.
GpuMemory memoryOfGpu(int device) {
    const GpuIndex gpu(device);
    const GpuSystem::Memory memory = GpuSystem::instance().memoryOf(gpu);
    return GpuMemory{device, GpuSystem::instance().nameOf(gpu), memory.freeBytes, memory.totalBytes};
}

/**
 * @brief Asks each wanted GPU that exists for its memory.
 * @param wanted The indices of the GPUs to ask about.
 * @param count Receives how many GPUs the computer has, 0 if it has none to use.
 * @return The memory of each wanted GPU that exists, by index.
 */
std::vector<GpuMemory> gpuMemory(const std::set<int>& wanted, int& count) {
    std::vector<GpuMemory> found;
    count = countGpus();
    for (int device : wanted)
        if (device >= 0 && device < count) found.push_back(memoryOfGpu(device));
    return found;
}

/// @return Whether the GPUs that hold fields can read each other's memory, if this computer has all of them; unknown otherwise.
std::optional<bool> peerAccessOf(const SimulationConfig& config, int gpuCount) {
    const std::set<int> gpus = config.fieldDevices();
    if (gpus.empty() || *gpus.rbegin() >= gpuCount || *gpus.begin() < 0) return std::nullopt;
    return gpusCanReadEachOther(gpus);
}

} // namespace

int countGpus() { return static_cast<int>(GpuSystem::instance().count()); }

bool gpusCanReadEachOther(const std::set<int>& gpus) {
    const GpuSystem& system = GpuSystem::instance();
    for (int reader : gpus)
        for (int owner : gpus)
            if (reader != owner && !system.canRead(GpuIndex(reader), GpuIndex(owner))) return false;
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
