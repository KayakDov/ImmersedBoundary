/**
 * @file ResourceEstimate.cpp
 * @ingroup cfd_solver
 * @brief Implementation of the estimate of what a run needs.
 */

#include "ResourceEstimate.h"

#include <map>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

#include "SimulationConfigSchema.h"
#include "fields/StaggeredGrid.h"
#include "output/RunLog.h"
#include "output/Tecplot.h"
#include "setup/AverageFlow.h"
#include "setup/CheckpointIO.h"
#include "setup/ConvDdd.h"
#include "setup/GhostLayers.h"

namespace resource_estimate {

namespace {

/// @brief How many arrays GpuSolverBuilder allocates for each kind of field: a solution and a right-hand side, and for the time-dependent fields a second time level.
constexpr uint64_t kBuffersOfASolvedField = 2, kBuffersOfATimeDependentField = 3;

/// @brief The longest a progress report of Conv.out is: its two lines at their widest, with a margin.
constexpr uint64_t kLargestProgressReportBytes = 200;

/// @brief The longest a mesh table line of Conv.out is.
constexpr uint64_t kLargestMeshTableLineBytes = 74;

/// @brief What Conv.out holds besides the progress reports and the mesh tables: its header, the notes about the start, the final report and the lines about snapshots, with room to spare.
constexpr uint64_t kOtherConvOutBytes = 4096;

/// @brief The longest a line of Conv.out about a snapshot is.
constexpr uint64_t kLargestSnapshotLineBytes = 128;

/// @return The cells of a field with these extents.
uint64_t cellCount(const XYZ<int>& extents) { return (uint64_t)extents.x * (uint64_t)extents.y * (uint64_t)extents.z; }

/// @return The points of a field's Tecplot file, which are its cells and a layer past each wall.
XYZ<size_t> pointsWithWalls(const XYZ<int>& extents) { return XYZ<size_t>((size_t)extents.x + 2, (size_t)extents.y + 2, (size_t)extents.z + 2); }

/// @return The points of a Tecplot file of cells without wall layers.
XYZ<size_t> pointsWithoutWalls(const XYZ<int>& extents) { return XYZ<size_t>((size_t)extents.x, (size_t)extents.y, (size_t)extents.z); }

/// @brief One field as the estimate sees it: where it lives and what it holds there.
struct Placement {
    std::string section;  ///< The field's section of the file, such as "gpu.pressure".
    int device;           ///< The GPU it lives on.
    XYZ<int> extents;     ///< Its cell counts.
    uint64_t buffers;     ///< How many arrays of that size it holds.
};

/// @return The fields of the run in the order GpuSolverBuilder builds them, each with the arrays it holds.
std::vector<Placement> placementsOf(const SimulationConfig& config) {
    const StaggeredGrid grid(config);
    return {{"gpu.temperature", config.gpuTemperature.device, grid.cellCentred(), kBuffersOfATimeDependentField},
            {"gpu.velocity_x", config.gpuVelocity.x.device, grid.velocity(0), kBuffersOfATimeDependentField},
            {"gpu.velocity_y", config.gpuVelocity.y.device, grid.velocity(1), kBuffersOfATimeDependentField},
            {"gpu.velocity_z", config.gpuVelocity.z.device, grid.velocity(2), kBuffersOfATimeDependentField},
            {"gpu.pressure", config.gpuPressure.device, grid.cellCentred(), kBuffersOfASolvedField + 1},
            {"gpu.electric_potential", config.gpuPotential.device, grid.potential(), kBuffersOfASolvedField}};
}

/**
 * @param extents A field's cell counts.
 * @return The cells of the matrices that its solver keeps: along each axis the library builds an array of n rows and 2n+1 columns, holding
 * the n by n matrix of eigenvectors, the n by n matrix that undoes it, and the n eigenvalues.
 */
uint64_t solverCells(const XYZ<int>& extents) {
    uint64_t cells = 0;
    for (size_t axis = 0; axis < 3; ++axis) cells += (uint64_t)extents[axis] * (2 * (uint64_t)extents[axis] + 1);
    return cells;
}

/// @return The cells of the arrays a DeviceMesh holds: along each axis the cell widths (n+1) and the gaps between centres (n+2), and the conduction profile along x (Nx+3).
uint64_t meshCells(const XYZ<int>& intervals) {
    uint64_t cells = (uint64_t)intervals.x + 3;
    for (size_t axis = 0; axis < 3; ++axis) cells += 2 * (uint64_t)intervals[axis] + 3;
    return cells;
}

/// @return The GPU's entry in the list, added if the list has none yet.
GpuUse& useOf(std::vector<GpuUse>& gpus, int device) {
    for (GpuUse& gpu : gpus)
        if (gpu.device == device) return gpu;
    gpus.push_back({device, {}, 0, 0, 0, 0});
    return gpus.back();
}

/// @return What each GPU holds, by index.
std::vector<GpuUse> gpuUses(const SimulationConfig& config, uint64_t bytesPerNumber) {
    std::vector<GpuUse> gpus;
    for (const Placement& field : placementsOf(config)) {
        GpuUse& gpu = useOf(gpus, field.device);
        gpu.holds.push_back(field.section);
        gpu.fieldBytes += field.buffers * cellCount(field.extents) * bytesPerNumber;
        gpu.solverBytes += solverCells(field.extents) * bytesPerNumber;
    }
    for (GpuUse& gpu : gpus) gpu.meshBytes = meshCells(config.gridIntervals) * bytesPerNumber;
    if (config.timeAveragingEnabled) {
        const StaggeredGrid grid(config);
        for (size_t axis = 0; axis < 3; ++axis) useOf(gpus, config.gpuVelocity[axis].device).averageBytes += cellCount(grid.velocity(axis)) * bytesPerNumber;
        const uint64_t modes = 2 * (uint64_t)config.fourierFrequencies.size();
        useOf(gpus, config.gpuTemperature.device).averageBytes += (1 + modes) * cellCount(grid.cellCentred()) * bytesPerNumber;
        useOf(gpus, config.gpuPressure.device).averageBytes += cellCount(grid.cellCentred()) * bytesPerNumber;
    }
    std::sort(gpus.begin(), gpus.end(), [](const GpuUse& a, const GpuUse& b) { return a.device < b.device; });
    return gpus;
}

/// @brief The fields a kernel can read from another GPU, named by the buffer it reads.
enum class Source { VelocityX, VelocityY, VelocityZ, Pressure, Potential, Temperature, Correction };

/// @return The GPU that holds the field a source is read from.
int deviceOfSource(const SimulationConfig& config, Source source) {
    switch (source) {
        case Source::VelocityX: return config.gpuVelocity.x.device;
        case Source::VelocityY: return config.gpuVelocity.y.device;
        case Source::VelocityZ: return config.gpuVelocity.z.device;
        case Source::Pressure: case Source::Correction: return config.gpuPressure.device;
        case Source::Potential: return config.gpuPotential.device;
        default: return config.gpuTemperature.device;
    }
}

/// @brief One kernel's reads: the GPU it runs on and the buffers it reads.
struct Reads {
    int reader;                 ///< The GPU of the kernel.
    std::vector<Source> from;   ///< The buffers it reads.
};

/// @return What the kernels between two releases of the copies read: those of the solves of a step before the pressure correction.
std::vector<Reads> firstPhaseReads(const SimulationConfig& config) {
    const std::vector<Source> velocity = {Source::VelocityX, Source::VelocityY, Source::VelocityZ};
    return {{config.gpuTemperature.device, velocity},
            {config.gpuPotential.device, velocity},
            {config.gpuVelocity.x.device, {Source::VelocityX, Source::VelocityY, Source::VelocityZ, Source::Pressure, Source::Potential}},
            {config.gpuVelocity.y.device, {Source::VelocityX, Source::VelocityY, Source::VelocityZ, Source::Pressure}},
            {config.gpuVelocity.z.device, {Source::VelocityX, Source::VelocityY, Source::VelocityZ, Source::Pressure, Source::Potential, Source::Temperature}}};
}

/// @return What the kernels of the projection read: the solved velocity for the correction's source, and the correction for each velocity.
std::vector<Reads> secondPhaseReads(const SimulationConfig& config) {
    return {{config.gpuPressure.device, {Source::VelocityX, Source::VelocityY, Source::VelocityZ}},
            {config.gpuVelocity.x.device, {Source::Correction}},
            {config.gpuVelocity.y.device, {Source::Correction}},
            {config.gpuVelocity.z.device, {Source::Correction}}};
}

/// @return The cells of the field that a source is read from.
uint64_t cellsOfSource(const StaggeredGrid& grid, Source source) {
    switch (source) {
        case Source::VelocityX: return cellCount(grid.velocity(0));
        case Source::VelocityY: return cellCount(grid.velocity(1));
        case Source::VelocityZ: return cellCount(grid.velocity(2));
        case Source::Potential: return cellCount(grid.potential());
        default: return cellCount(grid.cellCentred());
    }
}

/// @return The buffers of other GPUs that the kernels of one phase read on `device`, each once.
std::vector<Source> farSourcesRead(const SimulationConfig& config, const std::vector<Reads>& phase, int device) {
    std::vector<Source> needed;
    for (const Reads& reads : phase)
        if (reads.reader == device)
            for (Source source : reads.from)
                if (deviceOfSource(config, source) != device && std::find(needed.begin(), needed.end(), source) == needed.end()) needed.push_back(source);
    return needed;
}

/// @return For each field size in cells, how many copies of that size `device` holds at once in `phase`.
std::map<uint64_t, uint64_t> copiesBySize(const SimulationConfig& config, const std::vector<Reads>& phase, int device) {
    const StaggeredGrid grid(config);
    std::map<uint64_t, uint64_t> counts;
    for (Source source : farSourcesRead(config, phase, device)) ++counts[cellsOfSource(grid, source)];
    return counts;
}

/// @return For each field size in cells, the most copies of that size `device` holds at once in either phase, which is how many its pool keeps.
std::map<uint64_t, uint64_t> poolOf(const SimulationConfig& config, int device) {
    std::map<uint64_t, uint64_t> pool = copiesBySize(config, firstPhaseReads(config), device);
    for (const auto& [cells, count] : copiesBySize(config, secondPhaseReads(config), device)) pool[cells] = std::max(pool[cells], count);
    return pool;
}

/// @brief Adds to every GPU the memory of the copies its pool keeps.
void addCopyBytes(const SimulationConfig& config, uint64_t bytesPerNumber, std::vector<GpuUse>& gpus) {
    for (GpuUse& gpu : gpus)
        for (const auto& [cells, count] : poolOf(config, gpu.device)) gpu.copyBytes += cells * count * bytesPerNumber;
}

/**
 * @param config The configuration.
 * @param bytesPerNumber The size of the run's numbers.
 * @return The most computer memory the run holds at one moment. Writing a checkpoint brings the nine arrays of the flow down from the GPUs and,
 * for Conv.ddd, forms one more array with its wall layers in double precision. Ending a time average holds the accumulators and their copies with walls.
 */
uint64_t hostBytesOf(const SimulationConfig& config, uint64_t bytesPerNumber) {
    const StaggeredGrid grid(config);
    const uint64_t checkpointArrays = CheckpointIO::sizeInBytes(grid, (int)bytesPerNumber) - sizeof(CheckpointHeader) - bytesPerNumber;
    const uint64_t paddedForConvDdd = config.alsoWriteConvDdd ? cellCount(ghost_layers::paddedExtents(grid.cellCentred())) * sizeof(double) : 0;
    uint64_t most = checkpointArrays + paddedForConvDdd;
    if (config.timeAveragingEnabled) {
        const uint64_t arrays = std::max<uint64_t>(6, 2 + 4 * (uint64_t)config.fourierFrequencies.size());
        most = std::max(most, arrays * cellCount(ghost_layers::paddedExtents(grid.cellCentred())) * bytesPerNumber);
    }
    return most;
}

/// @return The length of the six field files, which are Tmpr.dat, Vx.dat, Vy.dat, Vz.dat, Potential.dat and Pres.dat, of a snapshot.
uint64_t sixFieldFilesBytes(const StaggeredGrid& grid) {
    return Tecplot::scalarFileBytes(pointsWithWalls(grid.cellCentred()), "Tmpr") + Tecplot::scalarFileBytes(pointsWithWalls(grid.velocity(0)), "Vx") +
           Tecplot::scalarFileBytes(pointsWithWalls(grid.velocity(1)), "Vy") + Tecplot::scalarFileBytes(pointsWithWalls(grid.velocity(2)), "Vz") +
           Tecplot::scalarFileBytes(pointsWithWalls(grid.potential()), "Potential") + Tecplot::scalarFileBytes(pointsWithoutWalls(grid.cellCentred()), "Prs");
}

/// @return The length of a file of five Fortran records, which Average_velocity.ddd and SteadyState.ddd are: the three velocity components and the temperature with their wall layers, and the pressure without.
uint64_t fiveRecordsFileBytes(const StaggeredGrid& grid, uint64_t bytesPerNumber) {
    uint64_t bytes = Tecplot::fortranRecordBytes(cellCount(ghost_layers::paddedExtents(grid.cellCentred())), bytesPerNumber) +
                     Tecplot::fortranRecordBytes(cellCount(grid.cellCentred()), bytesPerNumber);
    for (size_t axis = 0; axis < 3; ++axis)
        bytes += Tecplot::fortranRecordBytes(cellCount(ghost_layers::paddedExtents(grid.velocity(axis))), bytesPerNumber);
    return bytes;
}

/// @return `howMany` files of one kind, added to `files` unless there are none.
void addFiles(std::vector<FileUse>& files, const std::string& name, const std::string& note, uint64_t bytesOfOne, uint64_t howMany, bool isExact) {
    if (howMany > 0) files.push_back({name, note, bytesOfOne, howMany, isExact});
}

/// @return The length of Conv.out at its longest.
uint64_t convOutBytes(const SimulationConfig& config, long long steps, uint64_t snapshots) {
    const uint64_t reports = (uint64_t)(steps / config.printEvery);
    const uint64_t tables = config.printMeshTables
        ? ((uint64_t)config.gridIntervals.x + (uint64_t)config.gridIntervals.y + (uint64_t)config.gridIntervals.z + 9) * kLargestMeshTableLineBytes + 128 : 0;
    return kOtherConvOutBytes + tables + reports * kLargestProgressReportBytes + snapshots * kLargestSnapshotLineBytes;
}

/// @return The files that the run writes, each kind with its length and how many there are.
std::vector<FileUse> filesOf(const SimulationConfig& config, long long steps, uint64_t bytesPerNumber) {
    const StaggeredGrid grid(config);
    std::vector<FileUse> files;
    const uint64_t checkpointWrites = (uint64_t)(steps / config.checkpointEvery) + 1;
    addFiles(files, "checkpoint.cfdc", "written " + std::to_string(checkpointWrites) + (checkpointWrites == 1 ? " time, over the one before" : " times, each over the one before"),
             CheckpointIO::sizeInBytes(grid, (int)bytesPerNumber), 1, true);
    if (config.alsoWriteConvDdd)
        addFiles(files, "Conv.ddd", "written with the checkpoint, in 8-byte numbers whatever the precision of the run", ConvDdd::fileBytes(config.gridIntervals), 1, true);
    const uint64_t snapshots = config.snapshotEvery > 0 ? (uint64_t)(steps / config.snapshotEvery) : 0;
    addFiles(files, "snapshot_step_########/ (six files in each folder)", "one folder every " + std::to_string(config.snapshotEvery) + " steps", sixFieldFilesBytes(grid), snapshots, true);
    if (config.writeFieldSnapshots) addFiles(files, "Tmpr.dat, Vx.dat, Vy.dat, Vz.dat, Potential.dat, Pres.dat", "at the end of the run", sixFieldFilesBytes(grid), 1, true);
    if (config.timeAveragingEnabled) {
        const int frequencies = (int)config.fourierFrequencies.size();
        addFiles(files, "Vx_av.dat, Vy_av.dat, Vz_av.dat, Tmpr_av.dat", "time averaging, at the end of the run",
                 Tecplot::scalarFileBytes(pointsWithWalls(grid.velocity(0)), "Vx") + Tecplot::scalarFileBytes(pointsWithWalls(grid.velocity(1)), "Vy") +
                 Tecplot::scalarFileBytes(pointsWithWalls(grid.velocity(2)), "Vz") + Tecplot::scalarFileBytes(pointsWithWalls(grid.cellCentred()), "Tmpr"), 1, true);
        addFiles(files, "Amplitudes.dat", "time averaging, with " + std::to_string(frequencies) + (frequencies == 1 ? " frequency" : " frequencies"),
                 Tecplot::amplitudesFileBytes(pointsWithWalls(grid.cellCentred()), frequencies), 1, true);
        addFiles(files, "Average_velocity.ddd", "time averaging", fiveRecordsFileBytes(grid, bytesPerNumber), 1, true);
        if (config.writePressureAverage) addFiles(files, "Pres_av.dat", "time averaging", Tecplot::scalarFileBytes(pointsWithoutWalls(grid.cellCentred()), "Prs"), 1, true);
    }
    if (config.writeSteadyStateDdd) addFiles(files, "SteadyState.ddd", "at the end of the run", fiveRecordsFileBytes(grid, bytesPerNumber), 1, true);
    addFiles(files, "Psi_Yaverage.dat, Tmpr_Yaverage.dat", "the flow averaged along y, at the end of the run", AverageFlow::fileBytes(config.gridIntervals), 1, true);
    if (config.writeSerieAndHistory) {
        const uint64_t lines = (uint64_t)(steps / config.serieEvery);
        const uint64_t seriesFiles = 2 + config.extraHistoryProbeCount();
        addFiles(files, "Serie.dat, History.dat" + std::string(config.extraHistoryProbeCount() > 0 ? ", History_extra_1.dat and on" : ""),
                 std::to_string(lines) + " lines in each, added to what earlier runs left", lines * RunLog::kLargestSerieLineBytes, seriesFiles, false);
    }
    if (config.writeCpuTime) addFiles(files, "Cpu.dat", "the seconds the integration took, a line added by each run", RunLog::kLargestCpuLineBytes, 1, false);
    addFiles(files, "Conv.out", "this run's text", convOutBytes(config, steps, snapshots), 1, false);
    return files;
}

/// @return The text `value` prints as with up to four significant digits.
std::string shortNumber(double value) {
    char text[32];
    std::snprintf(text, sizeof text, "%.4g", value);
    return text;
}

} // namespace

long long stepsOfARun(double runDuration, double timeStep) {
    constexpr double kMostStepsToCount = 1e8;
    if (runDuration / timeStep > kMostStepsToCount) return (long long)std::ceil(runDuration / timeStep);
    long long steps = 0;
    double clock = 0.0;
    const double endTime = clock + runDuration;
    do {
        clock += timeStep;
        ++steps;
    } while (clock < endTime);
    return steps;
}

Estimate estimate(const SimulationConfig& config) {
    const uint64_t bytesPerNumber = config.precision == Precision::Single ? sizeof(float) : sizeof(double);
    Estimate result;
    result.intervals = config.gridIntervals;
    result.precision = config.precision;
    result.runDuration = config.runDuration;
    result.timeStep = config.timeStep;
    long long steps = stepsOfARun(config.runDuration, config.timeStep);
    result.stopsAtStepLimit = config.enforceMaxIterations && config.maxIterations < steps;
    if (result.stopsAtStepLimit) steps = config.maxIterations;
    result.steps = steps;
    result.sharing = config.fieldSharing;
    result.gpus = gpuUses(config, bytesPerNumber);
    addCopyBytes(config, bytesPerNumber, result.gpus);
    result.hostBytes = hostBytesOf(config, bytesPerNumber);
    result.files = filesOf(config, steps, bytesPerNumber);
    const StaggeredGrid grid(config);
    result.replacementBytes = std::max(CheckpointIO::sizeInBytes(grid, (int)bytesPerNumber), config.alsoWriteConvDdd ? ConvDdd::fileBytes(config.gridIntervals) : 0);
    result.outputDirectory = config.outputDirectory;
    return result;
}

std::string humanBytes(uint64_t bytes) {
    if (bytes < 1024) return std::to_string(bytes) + " B";
    const char* const units[] = {"KiB", "MiB", "GiB", "TiB", "PiB"};
    double value = (double)bytes / 1024.0;
    size_t unit = 0;
    while (value >= 1023.5 && unit + 1 < sizeof units / sizeof units[0]) {
        value /= 1024.0;
        ++unit;
    }
    char text[48];
    std::snprintf(text, sizeof text, value < 9.995 ? "%.2f %s" : (value < 99.95 ? "%.1f %s" : "%.0f %s"), value, units[unit]);
    return text;
}

std::string lackingGpusMessage(const Estimate& estimate, int gpuCount) {
    std::vector<std::string> lacking;
    for (const GpuUse& gpu : estimate.gpus) {
        if (gpu.device < gpuCount) continue;
        std::string holds;
        for (const std::string& section : gpu.holds) holds += (holds.empty() ? "" : ", ") + section;
        lacking.push_back("GPU " + std::to_string(gpu.device) + " (" + holds + ")");
    }
    if (lacking.empty()) return "";
    std::string named;
    for (size_t i = 0; i < lacking.size(); ++i) named += (i == 0 ? "" : (i + 1 == lacking.size() ? " and " : ", ")) + lacking[i];
    const std::string has = gpuCount == 0 ? "no CUDA GPU" : (gpuCount == 1 ? "1 GPU, numbered 0" : std::to_string(gpuCount) + " GPUs, numbered 0 to " + std::to_string(gpuCount - 1));
    return "The configuration puts fields on " + named + ", and this computer has " + has +
           ". Set gpu_index_that_holds_and_solves_this_field in each of those gpu sections to a GPU that this computer has.";
}

std::string lackingGpusMessage(const SimulationConfig& config) { return lackingGpusMessage(estimate(config), countGpus()); }

namespace {

/// @return The sentence that says how many steps there are and where the number comes from.
std::string stepsSentence(const Estimate& estimate) {
    std::ostringstream text;
    text << "Time steps: at most " << estimate.steps << " (numerics.delta_t " << shortNumber(estimate.runDuration) << " divided by numerics.time_step_size "
         << shortNumber(estimate.timeStep) << ")";
    if (estimate.stopsAtStepLimit) text << ", the limit that numerics.maximum_number_of_time_steps sets";
    else text << ", fewer if every residual falls below numerics.stop_early_when_largest_residual_is_below first";
    text << ". How long they take depends on the GPU and the grid, which the settings do not say.\n\nTo time a few steps on this computer, set program.what_to_do_with_this_file to \"measure_speed\" in the file and run it again.";
    return text.str();
}

/// @return The advice that follows a GPU that is too small for what it holds.
std::string advice(const Estimate& estimate) {
    std::string text = "To make it fit: use a coarser grid, or move fields to a GPU with room with the gpu_index_that_holds_and_solves_this_field settings of the gpu sections";
    if (estimate.precision == Precision::Double) text += ", or set numerics.floating_point_precision to single, which halves the memory";
    return text + ".";
}

/// @return Whether the estimate counts copies of other GPUs' fields: when they are asked for, and when "automatic" finds that the GPUs cannot read each other (unknown counts as they can).
bool countsCopies(const Estimate& estimate, const MachineResources& machine) {
    if (estimate.gpus.size() < 2) return false;
    return copiesFields(estimate.sharing, machine.gpusReadEachOther.value_or(true));
}

} // namespace

uint64_t gpuBytesNeeded(const Estimate& estimate, const GpuUse& use, const MachineResources& machine) {
    return countsCopies(estimate, machine) ? use.totalWithCopies() : use.total();
}

namespace {

/// @return What this computer's answer about one GPU says, in a sentence; empty if there is nothing to say because it has no GPU at all.
std::string gpuVerdict(const Estimate& estimate, const GpuUse& use, const MachineResources& machine) {
    const uint64_t needed = gpuBytesNeeded(estimate, use, machine);
    const GpuMemory* found = nullptr;
    for (const GpuMemory& gpu : machine.gpus)
        if (gpu.device == use.device) found = &gpu;
    std::ostringstream text;
    if (!found) {
        if (machine.gpuCount == 0) return "";
        if (use.device >= machine.gpuCount) text << "This computer has " << machine.gpuCount << (machine.gpuCount == 1 ? " GPU" : " GPUs") << ", so GPU " << use.device << " cannot be checked here.";
        else text << "This computer did not say how much memory its GPU " << use.device << " has free.";
        return text.str();
    }
    text << "This computer's GPU " << use.device << (found->name.empty() ? "" : " (" + found->name + ")") << " has " << humanBytes(found->freeBytes) << " free of "
         << humanBytes(found->totalBytes) << ": ";
    if (needed > found->freeBytes) text << "the run does NOT fit. " << advice(estimate);
    else if (needed * 10 > found->freeBytes * 9) text << "it fits, but with less than a tenth to spare, and CUDA's own memory is not counted.";
    else text << "it fits.";
    return text.str();
}

/**
 * @brief Writes a paragraph whose first line starts with a label that the other lines leave blank.
 * @param label The label, which must not be longer than `labelWidth`.
 * @param labelWidth The width of the column the label stands in.
 * @param text The paragraph, wrapped at 100 columns.
 * @param indent What every line starts with before the label's column.
 * @return The paragraph, each line ending in a newline.
 */
std::string hanging(const std::string& label, size_t labelWidth, const std::string& text, const std::string& indent) {
    std::string wrapped = config_schema::wrapText(text, 100, indent + std::string(labelWidth, ' '));
    std::string padded = label + std::string(labelWidth - std::min(label.size(), labelWidth), ' ');
    wrapped.replace(indent.size(), labelWidth, padded);
    return wrapped;
}

/// @return What a kind of file is called, with how many there are and how long each is where that says something.
std::string fileDescription(const FileUse& file) {
    std::string text = file.name;
    std::string more = file.note;
    if (file.howMany > 1) {
        const std::string each = std::string(file.isExact ? "" : "up to ") + humanBytes(file.bytesOfOne);
        const bool areFolders = file.name.rfind("snapshot_step", 0) == 0;
        more = std::to_string(file.howMany) + (areFolders ? " folders of " : " files of ") + each + (more.empty() ? "" : "; " + more);
    }
    return more.empty() ? text : text + " (" + more + ")";
}

} // namespace

namespace {

/// @return The names of the sections of the fields that a GPU holds, separated by commas.
std::string holdsOf(const GpuUse& gpu) {
    std::string holds;
    for (const std::string& section : gpu.holds) holds += (holds.empty() ? "" : ", ") + section;
    return holds;
}

/// @return The sentence about one GPU: what it needs, of what, which fields it holds, and whether this computer's GPU has room.
std::string gpuSentence(const Estimate& estimate, const GpuUse& gpu, const MachineResources& machine) {
    const bool copies = countsCopies(estimate, machine);
    std::string sentence = humanBytes(copies ? gpu.totalWithCopies() : gpu.total()) + " (fields " + humanBytes(gpu.fieldBytes) + ", solver matrices " + humanBytes(gpu.solverBytes) +
                           ", mesh " + humanBytes(gpu.meshBytes) + (gpu.averageBytes > 0 ? ", time averages " + humanBytes(gpu.averageBytes) : "") +
                           (copies ? ", copies of the other GPUs' fields " + humanBytes(gpu.copyBytes) : "") + ") holding " + holdsOf(gpu) + ".";
    const std::string verdict = gpuVerdict(estimate, gpu, machine);
    return verdict.empty() ? sentence : sentence + "\n\n" + verdict;
}

/// @return The part of the report about the memory of the GPUs, with the note of what is not counted.
std::string gpuMemoryText(const Estimate& estimate, const MachineResources& machine, const std::string& indent, const std::string& deeper) {
    std::ostringstream out;
    out << indent << "GPU memory, in " << (estimate.precision == Precision::Single ? "single" : "double") << " precision on a grid of " << estimate.intervals.x << " x "
        << estimate.intervals.y << " x " << estimate.intervals.z << " intervals:\n";
    size_t labelWidth = 0;
    for (const GpuUse& gpu : estimate.gpus) labelWidth = std::max(labelWidth, ("GPU " + std::to_string(gpu.device) + ": ").size());
    for (const GpuUse& gpu : estimate.gpus) out << hanging("GPU " + std::to_string(gpu.device) + ": ", labelWidth, gpuSentence(estimate, gpu, machine), deeper);
    if (machine.gpuCount == 0)
        out << config_schema::wrapText("No CUDA GPU was found on this computer, or CUDA could not be asked, so whether the run fits was not checked.", 100, deeper);
    out << config_schema::wrapText("Not counted: the memory that CUDA and its libraries keep on each GPU for themselves, usually a few hundred MiB, which nvidia-smi includes, "
                                   "and the little more that building each solver needs for a moment.", 100, deeper) << "\n";
    return out.str();
}

/// @return The paragraph about the computer's memory.
std::string hostMemoryText(const Estimate& estimate, const MachineResources& machine, const std::string& indent) {
    std::string host = "Computer memory: at most " + humanBytes(estimate.hostBytes) + ", at the moment a checkpoint is written and the flow comes down from the GPUs.";
    if (machine.hostAvailableBytes)
        host += " This computer has " + humanBytes(*machine.hostAvailableBytes) + " available: " + (estimate.hostBytes > *machine.hostAvailableBytes ? "that is NOT enough." : "enough.");
    host += " Not counted: reading a restart file or an initial-fields file, which holds the arrays it reads for a moment.";
    return config_schema::wrapText(host, 100, indent) + "\n";
}

/// @return The list of files, each with its size, and the sentence about the disk.
std::string diskText(const Estimate& estimate, const MachineResources& machine, const std::string& indent, const std::string& deeper) {
    std::ostringstream out;
    out << config_schema::wrapText("Disk space for the files in " + estimate.outputDirectory + " (a folder that holds files of an earlier run needs less):", 100, indent);
    std::vector<std::string> sizes;
    size_t sizeWidth = 0;
    for (const FileUse& file : estimate.files) {
        sizes.push_back((file.isExact ? "" : "up to ") + humanBytes(file.total()));
        sizeWidth = std::max(sizeWidth, sizes.back().size());
    }
    for (size_t i = 0; i < estimate.files.size(); ++i)
        out << hanging(std::string(sizeWidth - sizes[i].size(), ' ') + sizes[i] + "  ", sizeWidth + 2, fileDescription(estimate.files[i]), deeper);
    std::string disk = "At the end of the run the files take " + humanBytes(estimate.filesBytes()) + ". A checkpoint is written beside the one it replaces, so " +
                       humanBytes(estimate.replacementBytes) + " more is in use for a moment: " + humanBytes(estimate.diskBytes()) + " must be free.";
    if (machine.diskFreeBytes)
        disk += " The disk of " + machine.diskFolder + " has " + humanBytes(*machine.diskFreeBytes) + " free: " + (estimate.diskBytes() > *machine.diskFreeBytes ? "that is NOT enough." : "enough.");
    out << config_schema::wrapText(disk, 100, deeper);
    return out.str();
}

} // namespace

std::string render(const Estimate& estimate, const MachineResources& machine) {
    const std::string indent = "  ", deeper = "    ";
    return "\nWhat this run will need, worked out from the settings alone (nothing was run):\n\n" + config_schema::wrapText(stepsSentence(estimate), 100, indent) + "\n" +
           gpuMemoryText(estimate, machine, indent, deeper) + hostMemoryText(estimate, machine, indent) + diskText(estimate, machine, indent, deeper);
}

} // namespace resource_estimate
