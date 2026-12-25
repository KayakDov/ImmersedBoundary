/**
 * @file GpuSystem.cu
 * @brief Implementation of GpuSystem, which is where the library asks CUDA how many GPUs there are, which one a thread is on, what a GPU is called, how much memory it has,
 * and whether it can read another's memory.
 */

#include "../headers/Support/GpuSystem.h"

#include <cuda_runtime.h>

#include <stdexcept>

#include "deviceArrays/headers/handle.h"

namespace {

/// @return The number of the GPU as CUDA numbers it.
int deviceOf(GpuIndex gpu) { return static_cast<int>(gpu.index()); }

/// @return The words that name the GPU in a message.
std::string labelOf(GpuIndex gpu) { return "GPU " + std::to_string(gpu.index()); }

/// @return Whether CUDA's result is `expected`, which is an answer and no fault; the answer is then cleared from CUDA's error state, where a later check would take it for a fault.
bool wasAnswer(cudaError_t result, cudaError_t expected) {
    if (result != expected) return false;
    cudaGetLastError();
    return true;
}

/// @return Whether CUDA's result says that the computer has no GPU that the program can use, which is no fault of CUDA's.
bool saysNoGpuIsUsable(cudaError_t result) { return wasAnswer(result, cudaErrorNoDevice) || wasAnswer(result, cudaErrorInsufficientDriver); }

/**
 * @return How many GPUs CUDA says there are.
 * @throws std::runtime_error If CUDA refuses for any reason but that there is no GPU to use.
 */
size_t gpusAccordingToCuda() {
    int count = 0;
    const cudaError_t result = cudaGetDeviceCount(&count);
    if (saysNoGpuIsUsable(result)) return 0;
    CHECK_CUDA_ERROR(result);
    return static_cast<size_t>(count);
}

/// @return The name that CUDA gives the GPU.
std::string nameAccordingToCuda(size_t gpu) {
    cudaDeviceProp properties;
    CHECK_CUDA_ERROR(cudaGetDeviceProperties(&properties, static_cast<int>(gpu)));
    return properties.name;
}

/// @return The free and the total memory of the GPU that the calling thread is on.
GpuSystem::Memory memoryOfTheGpuOfTheThread() {
    GpuSystem::Memory memory{0, 0};
    CHECK_CUDA_ERROR(cudaMemGetInfo(&memory.freeBytes, &memory.totalBytes));
    return memory;
}

/// @brief Lets kernels on the GPU that the calling thread is on read the memory of `owner`; nothing changes if they already could.
void enablePeerAccessTo(GpuIndex owner) {
    const cudaError_t result = cudaDeviceEnablePeerAccess(deviceOf(owner), 0);
    if (!wasAnswer(result, cudaErrorPeerAccessAlreadyEnabled)) CHECK_CUDA_ERROR(result);
}

} // namespace

GpuSystem::GpuSystem() {
    const size_t count = gpusAccordingToCuda();
    for (size_t gpu = 0; gpu < count; ++gpu) names_.push_back(nameAccordingToCuda(gpu));
}

GpuSystem& GpuSystem::instance() {
    static GpuSystem gpus;
    return gpus;
}

size_t GpuSystem::count() const { return names_.size(); }

bool GpuSystem::exists(GpuIndex gpu) const { return gpu.index() < count(); }

std::optional<GpuIndex> GpuSystem::current() const {
    if (count() == 0) return std::nullopt;
    return GpuIndex::current();
}

void GpuSystem::requireExists(GpuIndex gpu) const {
    if (!exists(gpu))
        throw std::out_of_range(labelOf(gpu) + " does not exist; the number of GPUs on this computer is " + std::to_string(count()) + ".");
}

const std::string& GpuSystem::nameOf(GpuIndex gpu) const {
    requireExists(gpu);
    return names_[gpu.index()];
}

GpuSystem::Memory GpuSystem::memoryOf(GpuIndex gpu) const {
    requireExists(gpu);
    return GpuIndex::switchDevice(gpu, memoryOfTheGpuOfTheThread);
}

bool GpuSystem::canRead(GpuIndex reader, GpuIndex owner) const {
    if (!exists(reader) || !exists(owner)) return false;
    if (reader == owner) return true;
    int possible = 0;
    CHECK_CUDA_ERROR(cudaDeviceCanAccessPeer(&possible, deviceOf(reader), deviceOf(owner)));
    return possible != 0;
}

void GpuSystem::allowReading(GpuIndex reader, GpuIndex owner) {
    requireExists(reader);
    requireExists(owner);
    if (reader != owner) enableReading(reader, owner);
}

void GpuSystem::enableReading(GpuIndex reader, GpuIndex owner) const {
    if (!canRead(reader, owner)) throw std::runtime_error(labelOf(reader) + " cannot read the memory of " + labelOf(owner) + ": CUDA says that they are not peers.");
    GpuIndex::switchDevice(reader, [owner] { enablePeerAccessTo(owner); });
}
