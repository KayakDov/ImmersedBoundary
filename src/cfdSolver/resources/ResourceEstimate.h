/**
 * @file ResourceEstimate.h
 * @ingroup cfd_solver
 * @brief What a run will need, worked out from its settings before anything is run: GPU memory, computer memory, disk space and time steps.
 *
 * A file that says "check_settings" (program.what_to_do_with_this_file) gets this after the settings, so that a person can see whether a grid fits on the GPUs and the disk before
 * waiting for a run to fail. The arithmetic follows the code that allocates and the code that writes: the fields a GPU holds are the
 * buffers GpuSolverBuilder allocates for them, and each file's length comes from the function of its writer that gives it
 * (CheckpointIO::sizeInBytes, ConvDdd::fileBytes, Tecplot::scalarFileBytes and the others). Tests compare every figure with what a real
 * run allocates and writes.
 *
 * The estimate is made from the settings alone. It says how many time steps there are and not how long they take, which depends on the GPU:
 * a file that says "check_settings" times a few steps on the computer that runs it, if the file has no mistake and the computer can take them.
 */

#ifndef CFDSOLVER_RESOURCEESTIMATE_H
#define CFDSOLVER_RESOURCEESTIMATE_H

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "MachineResources.h"
#include "src/cfdSolver/config/SimulationConfig.h"
#include "src/cfdSolver/lyapunov/LyapunovPlan.h"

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
    uint64_t measurementBytes = 0;    ///< The states that a measurement of the Lyapunov exponents keeps beside the solver, on the GPU that holds the fields; zero for a run.

    /// @return Everything counted for this GPU when the GPUs read each other's memory directly.
    uint64_t total() const { return fieldBytes + solverBytes + meshBytes + averageBytes + measurementBytes; }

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
 * @brief What the start-up of a run or of a measurement takes: the first stretch of a fresh run, taken at a smaller time step, which numerics.total_time and the warm-up do not count.
 */
struct StartUpUse {
    long long steps = 0; ///< The steps of the start-up; 0 if there is none.
    double duration = 0; ///< Simulated time of the start-up, numerics.start_up_total_time.
    double timeStep = 0; ///< numerics.start_up_time_step_size.
};

/**
 * @ingroup cfd_solver
 * @brief Everything the estimate says about a run.
 */
struct Estimate {
    XYZ<int> intervals = XYZ<int>::fill(0); ///< The grid intervals (Nx, Ny, Nz).
    Precision precision = Precision::Double; ///< The number type of the run.
    double runDuration = 0;              ///< Simulated time the run adds, numerics.total_time.
    double timeStep = 0;                 ///< numerics.time_step_size.
    StartUpUse startUp;                  ///< The start-up that comes before the steps counted in `steps`; none if its steps are 0.
    long long steps = 0;                 ///< The most time steps the run takes, counted as the run counts them from a clock at zero. For a measurement that several engines share, the steps of the busiest engine, which is how long it takes in steps.
    FieldSharing sharing = FieldSharing::Automatic; ///< gpu.how_gpus_share_fields.
    std::vector<GpuUse> gpus;            ///< Every GPU that holds a field, by index; for a measurement that several engines share, every GPU that an engine is on, which holds each of its engines, as "engine 1" and so on; for runs that go at the same time, every GPU that one is on, which holds each of its runs, as "run worker 1" and so on.
    std::vector<int> engineGpus;         ///< The GPU of each engine of a measurement, in the order of program.use_gpus; empty for a run, and for a measurement with one solver where the gpu settings put the fields.
    std::vector<int> runGpus;            ///< The GPU of each run that goes at the same time as the others, in the order of program.use_gpus; empty for runs that go one after the other.
    uint64_t hostBytes = 0;              ///< The most computer memory the run holds at one moment, which is when a checkpoint is written.
    std::vector<FileUse> files;          ///< Every kind of file the run writes.
    uint64_t replacementBytes = 0;       ///< What a file being replaced takes beside the old one: the longer of the checkpoints, which are written beside their old copies.
    int runs = 1;                        ///< How many runs the file asks for in all: the number in program.what_to_do_with_this_file at each point of its ranges, each run with a folder of its own.
    size_t sweepPoints = 1;              ///< How many points the ranges of the physics section make; one for a file with none.
    int runsAtEachPoint = 1;             ///< The number of runs in program.what_to_do_with_this_file.
    std::optional<LyapunovPlan> measurement; ///< What the file measures if it gives the settings of lyapunov_exponents, which it does in place of running: then `steps` counts the steps of the measurement, and no file is written.
    uint64_t stateBytes = 0;             ///< One state of the flow, the nine arrays of a checkpoint, when the file measures the exponents; zero for a run.

    /// @return How many solvers step the paths of a measurement: one for a run, and for a measurement that lists no engines.
    size_t engines() const { return engineGpus.empty() ? 1 : engineGpus.size(); }

    /// @return How many runs go at the same time: one for runs that go one after the other.
    size_t workers() const { return runGpus.empty() ? 1 : runGpus.size(); }

    /// @return How many of the runs that go at the same time are on the GPU that has most of them: one for runs that go one after the other.
    size_t mostWorkersOnAGpu() const {
        size_t most = 1;
        for (const int gpu : runGpus) most = std::max<size_t>(most, (size_t)std::count(runGpus.begin(), runGpus.end(), gpu));
        return most;
    }

    /// @return How many runs the busiest GPU makes one after another, at most: the runs divided between the runs that go at the same time, rounded up, and each of those that share the busiest
    /// GPU makes them as slowly as the others there leave it. The runs in all for runs that go one after the other.
    size_t runsInARow() const { return (((size_t)runs + workers() - 1) / workers()) * mostWorkersOnAGpu(); }

    /// @return The space all the files of one run take at the end of the run.
    uint64_t filesBytes() const {
        uint64_t bytes = 0;
        for (const FileUse& file : files) bytes += file.total();
        return bytes;
    }

    /// @return The space the files of every run take at the end: each run writes into a folder of its own.
    uint64_t allFilesBytes() const { return filesBytes() * (uint64_t)runs; }

    /// @return What the checkpoints that are being replaced take beside their old copies at one moment: those of every run that goes at the same time as the others.
    uint64_t replacementBytesAtOnce() const { return replacementBytes * (uint64_t)workers(); }

    /// @return The free disk space the runs need: the files of all of them, and the second copy that exists for a moment while a checkpoint is replaced.
    uint64_t diskBytes() const { return allFilesBytes() + replacementBytesAtOnce(); }
};

/**
 * @brief Works out what a run needs, or, for a file that gives the settings of lyapunov_exponents, what its measurement of the Lyapunov exponents needs.
 * @param config A configuration that loadConfig() has accepted.
 * @return The estimate. It does not look at this computer and cannot fail.
 */
Estimate estimate(const SimulationConfig& config);

/**
 * @param estimate What a run, or a measurement of the Lyapunov exponents, needs.
 * @return What the estimate is of, as one word: "measurement" when it has the plan of a measurement, and "run" when it has not.
 */
std::string kindOfWork(const Estimate& estimate);

/**
 * @param estimate What the file asks for.
 * @return What the file asks for in all, as the part of a sentence that follows "The file asks for": the number of runs and, where ranges make several points, how they are divided between the
 * points, and how they go, with the settings that say so: "10 runs, one after the other (program.what_to_do_with_this_file)", or "225 runs, 5 at each of the 45 points of the ranges, 2 at a time, on GPUs 0
 * and 1 (program.what_to_do_with_this_file and program.use_gpus)".
 */
std::string describeTheRuns(const Estimate& estimate);

/**
 * @param startUp What the start-up takes.
 * @param whatDoesNotCountIt The name of the setting that sets the length of what the start-up comes before, which the start-up's steps are not part of: numerics.total_time for a run, and the setting of the warm-up for a measurement.
 * @return The sentence that says what the start-up adds to the steps of a run or a measurement, with a space before it: its steps, the time step they take, the simulated time they cover, and that
 * `whatDoesNotCountIt` does not count them; nothing if the start-up has no steps.
 */
std::string startUpSentence(const StartUpUse& startUp, const std::string& whatDoesNotCountIt);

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
 * @return A message that names the GPUs the run puts fields on and this computer lacks, with the fields, and says what to change; for a measurement with engines, the GPUs that it puts engines
 * on, with the engines, and for runs that go at the same time, the GPUs that it puts runs on, and that program.use_gpus is what to change in both; empty if this computer has them all.
 */
std::string lackingGpusMessage(const Estimate& estimate, int gpuCount);

/**
 * @param config A run's configuration, or the configuration of a solver that a measurement makes for a stretch of its own, such as its start-up.
 * @return What lackingGpusMessage(const Estimate&, int) says when this computer has the GPUs that CUDA reports; empty if the computer has every GPU that the
 * configuration puts a field, an engine or a run on. Asks CUDA how many GPUs there are, and nothing more: it plans no measurement, so it does not refuse a configuration that no measurement
 * could be planned from.
 */
std::string lackingGpusMessage(const SimulationConfig& config);

/**
 * @param config A run's configuration.
 * @throws std::runtime_error, with the message that lackingGpusMessage(const SimulationConfig&) gives, if this computer lacks a GPU that the configuration puts a field, an engine or a run on.
 */
void requireTheGpus(const SimulationConfig& config);

/**
 * @param estimate What a run, or a measurement of the Lyapunov exponents, needs.
 * @param machine What this computer has.
 * @return Why this computer cannot take a few steps of the run, or of the measurement, as the file asks, to time them: it lacks a GPU that the file names, a GPU that it has is short of
 * the memory that the work needs there, or the computer's own memory is short of what a run needs; with what to change, where the file can change it. Empty if nothing stops it. A GPU or
 * a memory that the computer did not say anything about does not stop it.
 */
std::string whyItCannotBeTimed(const Estimate& estimate, const MachineResources& machine);

/**
 * @param config A run's configuration.
 * @return What whyItCannotBeTimed(const Estimate&, const MachineResources&) says for the estimate of the configuration and what this computer has. Asks CUDA about the GPUs.
 */
std::string whyItCannotBeTimed(const SimulationConfig& config);

/**
 * @brief Writes the estimate as the text that a file that says "check_settings" prints, with what this computer has beside each figure.
 * @param estimate What the run needs.
 * @param machine What this computer has.
 * @return The text, ending in a newline.
 */
std::string render(const Estimate& estimate, const MachineResources& machine);

} // namespace resource_estimate

#endif //CFDSOLVER_RESOURCEESTIMATE_H
