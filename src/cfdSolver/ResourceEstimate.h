/**
 * @file ResourceEstimate.h
 * @ingroup cfd_solver
 * @brief What a run will need, worked out from its settings before anything is run: GPU memory, computer memory, disk space and time steps.
 *
 * A file that says to check it (program.what_to_do_with_this_file) gets this after the settings, so that a person can see whether a grid fits on the GPUs and the disk before
 * waiting for a run to fail. The arithmetic follows the code that allocates and the code that writes: the fields a GPU holds are the
 * buffers GpuSolverBuilder allocates for them, and each file's length comes from the function of its writer that gives it
 * (CheckpointIO::sizeInBytes, ConvDdd::fileBytes, Tecplot::scalarFileBytes and the others). Tests compare every figure with what a real
 * run allocates and writes.
 *
 * The estimate is made from the settings alone. It says how many time steps there are and not how long they take, which depends on the GPU:
 * a file that says "measure_speed" times a few steps on the computer that runs it.
 */

#ifndef CFDSOLVER_RESOURCEESTIMATE_H
#define CFDSOLVER_RESOURCEESTIMATE_H

#include <cstdint>
#include <string>
#include <vector>

#include "MachineResources.h"
#include "SimulationConfig.h"

namespace resource_estimate {

/**
 * @ingroup cfd_solver
 * @brief What one GPU holds.
 */
struct GpuUse {
    int device;                       ///< The GPU's index, numbered as nvidia-smi numbers them.
    std::vector<std::string> holds;   ///< The fields that live on it, by the name of their section of the file, such as "gpu.pressure".
    uint64_t fieldBytes;              ///< The fields' arrays: each solution, each right-hand side, each second time level, and the pressure.
    uint64_t solverBytes;             ///< The matrices of eigenvectors that the solvers keep, at most: two axes that share their spacing share a matrix.
    uint64_t meshBytes;               ///< The mesh spacing and the conduction profile.
    uint64_t averageBytes;            ///< The accumulators of the time averages; zero when they are off.

    uint64_t copyBytes = 0;           ///< The memory for copies of other GPUs' fields, if the GPUs have to copy them to read them (gpu.how_gpus_share_fields).

    /// @return Everything counted for this GPU when the GPUs read each other's memory directly.
    uint64_t total() const { return fieldBytes + solverBytes + meshBytes + averageBytes; }

    /// @return Everything counted for this GPU when fields are copied between the GPUs.
    uint64_t totalWithCopies() const { return total() + copyBytes; }
};

/**
 * @ingroup cfd_solver
 * @brief One kind of file the run writes: how long each is, and how many there are at the end of the run.
 */
struct FileUse {
    std::string name;      ///< The file's name, or what the files of the kind are called.
    std::string note;      ///< When it is written; empty when the name says it all.
    uint64_t bytesOfOne;   ///< The length of one such file.
    uint64_t howMany;      ///< How many such files are on the disk when the run ends.
    bool isExact;          ///< Whether `bytesOfOne` is the length the writer produces (true), or a ceiling the length stays under (false).

    /// @return The space all the files of the kind take.
    uint64_t total() const { return bytesOfOne * howMany; }
};

/**
 * @ingroup cfd_solver
 * @brief Everything the estimate says about a run.
 */
struct Estimate {
    XYZ<int> intervals = XYZ<int>(0, 0, 0); ///< The grid intervals (Nx, Ny, Nz).
    Precision precision = Precision::Double; ///< The number type of the run.
    double runDuration = 0;              ///< Simulated time the run adds, numerics.delta_t.
    double timeStep = 0;                 ///< numerics.time_step_size.
    long long steps = 0;                 ///< The most time steps the run takes, counted as the run counts them from a clock at zero.
    bool stopsAtStepLimit = false;       ///< Whether the number of steps is the limit that numerics.maximum_number_of_time_steps sets.
    FieldSharing sharing = FieldSharing::Automatic; ///< gpu.how_gpus_share_fields.
    std::vector<GpuUse> gpus;            ///< Every GPU that holds a field, by index.
    uint64_t hostBytes = 0;              ///< The most computer memory the run holds at one moment, which is when a checkpoint is written.
    std::vector<FileUse> files;          ///< Every kind of file the run writes.
    uint64_t replacementBytes = 0;       ///< What a file being replaced takes beside the old one: the longer of the checkpoints, which are written beside their old copies.
    std::string outputDirectory;         ///< output.output_directory.

    /// @return The space all the files take at the end of the run.
    uint64_t filesBytes() const {
        uint64_t bytes = 0;
        for (const FileUse& file : files) bytes += file.total();
        return bytes;
    }

    /// @return The free disk space the run needs: its files, and the second copy that exists for a moment while a checkpoint is replaced.
    uint64_t diskBytes() const { return filesBytes() + replacementBytes; }
};

/**
 * @brief Works out what a run needs.
 * @param config A configuration that loadConfig() has accepted.
 * @return The estimate. It does not look at this computer and cannot fail.
 */
Estimate estimate(const SimulationConfig& config);

/**
 * @brief Counts the steps of a run as the run counts them: one at least, and then until the clock has reached the end time.
 * @param runDuration Simulated time to add.
 * @param timeStep The time step.
 * @return How many steps that is for a clock that starts at zero and gains `timeStep` in double precision at every step.
 */
long long stepsOfARun(double runDuration, double timeStep);

/**
 * @param bytes A length.
 * @return It as a person reads it: "812 B", "12.3 KiB", "4.56 MiB", "1.23 GiB". A unit is 1024 of the one before.
 */
std::string humanBytes(uint64_t bytes);

/**
 * @param estimate What a run needs.
 * @param use One GPU of the estimate.
 * @param machine What this computer has.
 * @return What the run holds on that GPU: with the copies of other GPUs' fields when the run makes them (gpu.how_gpus_share_fields, and whether the GPUs can read each other).
 */
uint64_t gpuBytesNeeded(const Estimate& estimate, const GpuUse& use, const MachineResources& machine);

/**
 * @param estimate What a run needs.
 * @param gpuCount How many CUDA GPUs this computer has.
 * @return A message that names the GPUs the run puts fields on and this computer lacks, with the fields, and says what to change; empty if this computer has them all.
 */
std::string lackingGpusMessage(const Estimate& estimate, int gpuCount);

/**
 * @param config A run's configuration.
 * @return What lackingGpusMessage(const Estimate&, int) says when this computer has the GPUs that CUDA reports; empty if the computer has every GPU that the
 * configuration puts a field on. Asks CUDA how many GPUs there are, and nothing more.
 */
std::string lackingGpusMessage(const SimulationConfig& config);

/**
 * @brief Writes the estimate as the text that a file that says to check it prints, with what this computer has beside each figure.
 * @param estimate What the run needs.
 * @param machine What this computer has.
 * @return The text, ending in a newline.
 */
std::string render(const Estimate& estimate, const MachineResources& machine);

} // namespace resource_estimate

#endif //CFDSOLVER_RESOURCEESTIMATE_H
