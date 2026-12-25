/**
 * @file GpuSystem.h
 * @brief The GPUs of the computer: how many there are, which one a thread is on, what each is called, how much memory it has, and whether one can read another's memory.
 * @ingroup device_arrays
 */

#ifndef GPU_SYSTEM_H
#define GPU_SYSTEM_H

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "GpuIndex.cuh"

/**
 * @class GpuSystem
 * @brief The one place that asks CUDA about the GPUs of the computer, through a single instance that is made the first time it is wanted.
 *
 * `GpuSystem::instance()` makes the instance on its first call, which is safe to make from several threads at once, and returns that same instance ever after.
 * The number of GPUs and their names do not change while the program runs, so the instance asks for them once, when it is made. Free memory changes, and whether a GPU can
 * read another's memory is cheap to ask, so those are asked each time.
 *
 * A question about a GPU runs on that GPU through GpuIndex::switchDevice(GpuIndex, Action), which puts the calling thread back on the GPU it was using, so no question leaves the
 * thread on another GPU.
 *
 * CUDA refusing a question is a fault, and the program does not go on after a fault: the question ends in the std::runtime_error that the rest of the library throws
 * (CHECK_CUDA_ERROR). The only answers that are no fault are that the computer has no GPU the program can use, which makes count() 0, and that peer access is already on.
 *
 * Moving a thread is GpuIndex's work and is not repeated here; this class is where the GPUs' number, names and memory, and peer access, are asked and set.
 */
class GpuSystem {

public:
    /// @brief The memory of one GPU at one moment, as cudaMemGetInfo reports it.
    struct Memory {
        size_t freeBytes;  ///< What no process is using; the memory that CUDA keeps for its own context on the GPU is already taken out.
        size_t totalBytes; ///< All of the GPU's memory.
    };

    /**
     * @return The one instance, which is made on the first call.
     * @throws std::runtime_error On a first call that finds CUDA refusing to say how many GPUs there are or what one is called, for any reason but that there is no GPU to use.
     */
    static GpuSystem& instance();

    /// @brief The instance is the only one there is, so it is not copied.
    GpuSystem(const GpuSystem&) = delete;

    /// @brief The instance is the only one there is, so it is not assigned.
    GpuSystem& operator=(const GpuSystem&) = delete;

    /// @return How many GPUs the computer has, which the CUDA_VISIBLE_DEVICES environment variable limits; 0 if CUDA says that there is no GPU to use, as on a computer without a driver.
    size_t count() const;

    /// @return Whether the computer has the GPU.
    bool exists(GpuIndex gpu) const;

    /**
     * @return The GPU that CUDA says the calling thread is on; nothing on a computer without a GPU.
     * @throws std::runtime_error If the computer has GPUs and CUDA cannot say.
     */
    std::optional<GpuIndex> current() const;

    /**
     * @param gpu A GPU of this computer.
     * @return The name of the GPU, which is empty if the GPU did not give one.
     * @throws std::out_of_range If the computer does not have the GPU.
     */
    const std::string& nameOf(GpuIndex gpu) const;

    /**
     * @brief Asks the GPU how much memory it has and how much of it is free now.
     *
     * Asking a GPU that no code has used yet makes CUDA set the GPU up, which takes a moment and takes some of its memory. The calling thread stays on the GPU it was on.
     * @param gpu A GPU of this computer.
     * @return The free and the total memory of the GPU.
     * @throws std::out_of_range If the computer does not have the GPU.
     * @throws std::runtime_error If the GPU does not answer.
     */
    Memory memoryOf(GpuIndex gpu) const;

    /**
     * @brief Asks whether kernels on one GPU can read memory that is on another.
     *
     * Changes nothing on any GPU. A GPU can read its own memory.
     * @param reader The GPU whose kernels would read.
     * @param owner The GPU whose memory would be read.
     * @return Whether the GPUs are peers in that direction; false if the computer lacks either.
     * @throws std::runtime_error If CUDA refuses to say.
     */
    bool canRead(GpuIndex reader, GpuIndex owner) const;

    /**
     * @brief Lets kernels on `reader` read memory that is on `owner`, which is called enabling peer access; it is already so if it has been done before, and nothing then changes.
     *
     * The calling thread stays on the GPU it was on.
     * @param reader The GPU whose kernels will read.
     * @param owner The GPU whose memory will be read.
     * @throws std::out_of_range If the computer lacks either GPU.
     * @throws std::runtime_error If `reader` cannot read the memory of `owner`, or CUDA refuses to let it.
     */
    void allowReading(GpuIndex reader, GpuIndex owner);

private:
    std::vector<std::string> names_; ///< The name of each GPU, in index order; what is made once, when the instance is.

    /// @brief Asks CUDA how many GPUs there are and what they are called.
    /// @throws std::runtime_error If CUDA refuses for any reason but that there is no GPU to use.
    GpuSystem();

    /// @throws std::out_of_range If the computer does not have the GPU.
    void requireExists(GpuIndex gpu) const;

    /// @brief Enables peer access from `reader` to `owner`, which are two different GPUs of this computer, after making sure that they are peers.
    void enableReading(GpuIndex reader, GpuIndex owner) const;
};

#endif // GPU_SYSTEM_H
