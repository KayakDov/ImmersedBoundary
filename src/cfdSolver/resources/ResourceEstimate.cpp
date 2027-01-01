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
#include <limits>
#include <sstream>
#include <stdexcept>

#include "src/cfdSolver/config/PlainText.h"
#include "src/cfdSolver/config/SimulationConfigSchema.h"
#include "src/cfdSolver/fields/StaggeredGrid.h"
#include "src/cfdSolver/lyapunov/EngineShares.h"
#include "src/cfdSolver/lyapunov/LyapunovProgressFile.h"
#include "src/cfdSolver/output/RunLog.h"
#include "src/cfdSolver/output/Tecplot.h"
#include "src/cfdSolver/runs/RunWords.h"
#include "src/cfdSolver/setup/AverageFlow.h"
#include "src/cfdSolver/setup/CheckpointIO.h"
#include "src/cfdSolver/setup/ConvDdd.h"
#include "src/cfdSolver/setup/GhostLayers.h"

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
            {"gpu.velocity.x", config.gpuVelocity.x.device, grid.velocity(0), kBuffersOfATimeDependentField},
            {"gpu.velocity.y", config.gpuVelocity.y.device, grid.velocity(1), kBuffersOfATimeDependentField},
            {"gpu.velocity.z", config.gpuVelocity.z.device, grid.velocity(2), kBuffersOfATimeDependentField},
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

/// @return `gpus` in the order of the GPUs' indices.
std::vector<GpuUse> inOrderOfDevice(std::vector<GpuUse> gpus) {
    std::sort(gpus.begin(), gpus.end(), [](const GpuUse& a, const GpuUse& b) { return a.device < b.device; });
    return gpus;
}

/// @brief Adds to `gpu` the field `field` that it holds: its name, its buffers and the matrices of its solver.
void addFieldTo(GpuUse& gpu, const Placement& field, uint64_t bytesPerNumber) {
    gpu.holds.push_back(field.section);
    gpu.fieldBytes += field.buffers * cellCount(field.extents) * bytesPerNumber;
    gpu.solverBytes += solverCells(field.extents) * bytesPerNumber;
}

/// @brief Adds to the GPUs the accumulators of the time averages, if they are kept: each lies on the GPU of the field it averages, and the temperature has its Fourier modes.
void addAverageBytes(std::vector<GpuUse>& gpus, const SimulationConfig& config, uint64_t bytesPerNumber) {
    if (!config.timeAveragingEnabled) return;
    const StaggeredGrid grid(config);
    for (size_t axis = 0; axis < 3; ++axis) useOf(gpus, config.gpuVelocity[axis].device).averageBytes += cellCount(grid.velocity(axis)) * bytesPerNumber;
    const uint64_t modes = 2 * (uint64_t)config.fourierFrequencies.size();
    useOf(gpus, config.gpuTemperature.device).averageBytes += (1 + modes) * cellCount(grid.cellCentred()) * bytesPerNumber;
    useOf(gpus, config.gpuPressure.device).averageBytes += cellCount(grid.cellCentred()) * bytesPerNumber;
}

/// @return What each GPU holds, by index.
std::vector<GpuUse> gpuUses(const SimulationConfig& config, uint64_t bytesPerNumber) {
    std::vector<GpuUse> gpus;
    for (const Placement& field : placementsOf(config)) addFieldTo(useOf(gpus, field.device), field, bytesPerNumber);
    for (GpuUse& gpu : gpus) gpu.meshBytes = meshCells(config.gridIntervals) * bytesPerNumber;
    addAverageBytes(gpus, config, bytesPerNumber);
    return inOrderOfDevice(gpus);
}

/// @brief Adds a complete solver to the GPU it is on: everything that it holds there, which is every field, and its name.
void addSolverTo(std::vector<GpuUse>& gpus, const GpuUse& solverUse, const std::string& name) {
    GpuUse& gpu = useOf(gpus, solverUse.device);
    gpu.holds.push_back(name);
    for (uint64_t GpuUse::*bytes : {&GpuUse::fieldBytes, &GpuUse::solverBytes, &GpuUse::meshBytes, &GpuUse::averageBytes}) gpu.*bytes += solverUse.*bytes;
}

/// @return What each GPU holds when a complete solver, with every field on its GPU, is on each of `solverGpus`, which are the engines of a measurement or the runs that go at the same time as
/// `what` says, "engine" or "run worker": by index, with the solvers on one GPU added, each named by `what` and its number from one.
std::vector<GpuUse> gpuUsesOfSolvers(const SimulationConfig& config, const std::vector<int>& solverGpus, const std::string& what, uint64_t bytesPerNumber) {
    std::vector<GpuUse> gpus;
    for (size_t solver = 0; solver < solverGpus.size(); ++solver)
        addSolverTo(gpus, gpuUses(config.withEveryFieldOn(solverGpus[solver]), bytesPerNumber).front(), what + " " + std::to_string(solver + 1));
    return inOrderOfDevice(gpus);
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
 * @return One state of the flow between steps, in bytes: the nine arrays of a checkpoint, which is what CfdSimulation::stateSize() counts.
 */
uint64_t stateBytesOf(const SimulationConfig& config, uint64_t bytesPerNumber) {
    return CheckpointIO::sizeInBytes(StaggeredGrid(config), (int)bytesPerNumber) - sizeof(CheckpointHeader) - bytesPerNumber;
}

/**
 * @param config The configuration.
 * @param bytesPerNumber The size of the run's numbers.
 * @return The most computer memory the run holds at one moment. Writing a checkpoint brings the nine arrays of the flow down from the GPUs and,
 * for Conv.ddd, forms one more array with its wall layers in double precision. Ending a time average holds the accumulators and their copies with walls.
 */
uint64_t hostBytesOf(const SimulationConfig& config, uint64_t bytesPerNumber) {
    const StaggeredGrid grid(config);
    const uint64_t checkpointArrays = stateBytesOf(config, bytesPerNumber);
    const uint64_t paddedForConvDdd = config.alsoWriteConvDdd ? cellCount(ghost_layers::paddedExtents(grid.cellCentred())) * sizeof(double) : 0;
    uint64_t most = checkpointArrays + paddedForConvDdd;
    if (config.timeAveragingEnabled) {
        const uint64_t arrays = std::max<uint64_t>(6, 2 + 4 * (uint64_t)config.fourierFrequencies.size());
        most = std::max(most, arrays * cellCount(ghost_layers::paddedExtents(grid.cellCentred())) * bytesPerNumber);
    }
    return most;
}

/// @return The length of the four files of the temperature and the three velocity components, which are Tmpr.dat, Vx.dat, Vy.dat and Vz.dat of a snapshot, and the same files of the time averages.
uint64_t temperatureAndVelocityFilesBytes(const StaggeredGrid& grid) {
    return Tecplot::scalarFileBytes(pointsWithWalls(grid.cellCentred()), "Tmpr") + Tecplot::scalarFileBytes(pointsWithWalls(grid.velocity(0)), "Vx") +
           Tecplot::scalarFileBytes(pointsWithWalls(grid.velocity(1)), "Vy") + Tecplot::scalarFileBytes(pointsWithWalls(grid.velocity(2)), "Vz");
}

/// @return The length of the six field files, which are Tmpr.dat, Vx.dat, Vy.dat, Vz.dat, Potential.dat and Pres.dat, of a snapshot.
uint64_t sixFieldFilesBytes(const StaggeredGrid& grid) {
    return temperatureAndVelocityFilesBytes(grid) + Tecplot::scalarFileBytes(pointsWithWalls(grid.potential()), "Potential") +
           Tecplot::scalarFileBytes(pointsWithoutWalls(grid.cellCentred()), "Prs");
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

/// @return How many folders of snapshots the run writes.
uint64_t snapshotFoldersOf(const SimulationConfig& config, long long steps) { return config.snapshotEvery > 0 ? (uint64_t)(steps / config.snapshotEvery) : 0; }

/// @return What to say of a file that is written `times` times, each over the one before.
std::string writtenOverItself(uint64_t times) { return "written " + std::to_string(times) + (times == 1 ? " time, over the one before" : " times, each over the one before"); }

/// @brief Adds checkpoint.cfdc, and Conv.ddd if it is written with it.
void addCheckpointFiles(std::vector<FileUse>& files, const SimulationConfig& config, long long steps, const StaggeredGrid& grid, uint64_t bytesPerNumber) {
    addFiles(files, "checkpoint.cfdc", writtenOverItself((uint64_t)(steps / config.checkpointEvery) + 1), CheckpointIO::sizeInBytes(grid, (int)bytesPerNumber), 1, true);
    if (config.alsoWriteConvDdd)
        addFiles(files, "Conv.ddd", "written with the checkpoint, in 8-byte numbers whatever the precision of the run", ConvDdd::fileBytes(config.gridIntervals), 1, true);
}

/// @brief Adds the folders of snapshots that are written during the run, and the files of the snapshot at its end.
void addSnapshotFiles(std::vector<FileUse>& files, const SimulationConfig& config, long long steps, const StaggeredGrid& grid) {
    addFiles(files, "snapshot_step_########/ (six files in each folder)", "one folder every " + std::to_string(config.snapshotEvery) + " steps", sixFieldFilesBytes(grid),
             snapshotFoldersOf(config, steps), true);
    if (config.writeFieldSnapshots) addFiles(files, "Tmpr.dat, Vx.dat, Vy.dat, Vz.dat, Potential.dat, Pres.dat", "at the end of the run", sixFieldFilesBytes(grid), 1, true);
}

/// @brief Adds the files of the time averages, if they are accumulated: the four fields, the amplitudes, the five records and, if it is written, the pressure.
void addTimeAveragingFiles(std::vector<FileUse>& files, const SimulationConfig& config, const StaggeredGrid& grid, uint64_t bytesPerNumber) {
    if (!config.timeAveragingEnabled) return;
    const int frequencies = (int)config.fourierFrequencies.size();
    addFiles(files, "Vx_av.dat, Vy_av.dat, Vz_av.dat, Tmpr_av.dat", "time averaging, at the end of the run", temperatureAndVelocityFilesBytes(grid), 1, true);
    addFiles(files, "Amplitudes.dat", "time averaging, with " + std::to_string(frequencies) + (frequencies == 1 ? " frequency" : " frequencies"),
             Tecplot::amplitudesFileBytes(pointsWithWalls(grid.cellCentred()), frequencies), 1, true);
    addFiles(files, "Average_velocity.ddd", "time averaging", fiveRecordsFileBytes(grid, bytesPerNumber), 1, true);
    if (config.writePressureAverage) addFiles(files, "Pres_av.dat", "time averaging", Tecplot::scalarFileBytes(pointsWithoutWalls(grid.cellCentred()), "Prs"), 1, true);
}

/// @brief Adds the files that are written once, at the end of the run: the steady state, if it is written, and the flow averaged along y.
void addEndOfRunFiles(std::vector<FileUse>& files, const SimulationConfig& config, const StaggeredGrid& grid, uint64_t bytesPerNumber) {
    if (config.writeSteadyStateDdd) addFiles(files, "SteadyState.ddd", "at the end of the run", fiveRecordsFileBytes(grid, bytesPerNumber), 1, true);
    addFiles(files, "Psi_Yaverage.dat, Tmpr_Yaverage.dat", "the flow averaged along y, at the end of the run", AverageFlow::fileBytes(config.gridIntervals), 1, true);
}

/// @brief Adds Serie.dat, History.dat and the History files of the extra probes, if they are written: a line in each for every recorded step.
void addSerieFiles(std::vector<FileUse>& files, const SimulationConfig& config, long long steps) {
    if (!config.writeSerieAndHistory) return;
    const uint64_t lines = (uint64_t)(steps / config.serieEvery);
    addFiles(files, "Serie.dat, History.dat" + std::string(config.extraHistoryProbeCount() > 0 ? ", History_extra_1.dat and on" : ""),
             std::to_string(lines) + " lines in each", lines * RunLog::kLargestSerieLineBytes, 2 + config.extraHistoryProbeCount(), false);
}

/// @brief Adds Cpu.dat, if it is written, and Conv.out.
void addTextFiles(std::vector<FileUse>& files, const SimulationConfig& config, long long steps) {
    if (config.writeCpuTime) addFiles(files, "Cpu.dat", "the seconds the integration took, one line", RunLog::kLargestCpuLineBytes, 1, false);
    addFiles(files, "Conv.out", "this run's text", convOutBytes(config, steps, snapshotFoldersOf(config, steps)), 1, false);
}

/// @return The files that the run writes, each kind with its length and how many there are.
std::vector<FileUse> filesOf(const SimulationConfig& config, long long steps, uint64_t bytesPerNumber) {
    const StaggeredGrid grid(config);
    std::vector<FileUse> files;
    addCheckpointFiles(files, config, steps, grid, bytesPerNumber);
    addSnapshotFiles(files, config, steps, grid);
    addTimeAveragingFiles(files, config, grid, bytesPerNumber);
    addEndOfRunFiles(files, config, grid, bytesPerNumber);
    addSerieFiles(files, config, steps);
    addTextFiles(files, config, steps);
    return files;
}

/// @return The text `value` prints as with up to four significant digits.
std::string shortNumber(double value) { return plain_text::numberText(value, 4); }

} // namespace

namespace {

/// @return An estimate that holds what the configuration says outright: the grid, the precision, the length of the run in time and in steps, the number of runs and how the fields share a GPU.
Estimate whatTheConfigurationSays(const SimulationConfig& config) {
    Estimate result;
    result.intervals = config.gridIntervals;
    result.precision = config.precision;
    result.runDuration = config.runDuration;
    result.timeStep = config.timeStep;
    result.startUp = {config.startUpSteps(), config.startUpDuration, config.startUpTimeStep};
    result.steps = SimulationConfig::stepsToCover(config.runDuration, config.timeStep);
    result.runs = (int)std::min<size_t>(config.totalRuns(), (size_t)std::numeric_limits<int>::max());
    result.sweepPoints = config.sweep.points();
    result.runsAtEachPoint = config.numberOfRuns;
    result.sharing = config.fieldSharing;
    return result;
}

/// @return What a file that is being replaced takes beside the old one: the longer of the checkpoints, which are written beside their old copies.
uint64_t replacementBytesOf(const SimulationConfig& config, uint64_t bytesPerNumber) {
    const StaggeredGrid grid(config);
    return std::max(CheckpointIO::sizeInBytes(grid, (int)bytesPerNumber), config.alsoWriteConvDdd ? ConvDdd::fileBytes(config.gridIntervals) : 0);
}

} // namespace

namespace {

/// @brief Says what a run writes: its files, and the second copy of a checkpoint that exists for a moment, and the computer's memory that writing a checkpoint takes.
void addWhatARunWrites(const SimulationConfig& config, uint64_t bytesPerNumber, Estimate& result) {
    result.hostBytes = hostBytesOf(config, bytesPerNumber) * result.workers();
    result.files = filesOf(config, result.steps, bytesPerNumber);
    result.replacementBytes = replacementBytesOf(config, bytesPerNumber);
}

/// @brief Adds the states that a measurement keeps to the GPU that holds the fields of its one solver.
void addTheStatesOfOneSolver(const LyapunovPlan& plan, Estimate& result) {
    if (!result.gpus.empty()) result.gpus.front().measurementBytes = plan.statesHeld() * result.stateBytes;
}

/// @brief Adds the states that a measurement keeps to the GPUs of its engines: the first engine's GPU holds the paths, and every other engine one state to step a path in.
void addTheStatesOfTheEngines(const LyapunovPlan& plan, Estimate& result) {
    useOf(result.gpus, result.engineGpus.front()).measurementBytes += plan.statesHeld() * result.stateBytes;
    for (size_t engine = 1; engine < result.engineGpus.size(); ++engine) useOf(result.gpus, result.engineGpus[engine]).measurementBytes += result.stateBytes;
}

/// @brief Adds the states that a measurement keeps to the GPUs of the runs that go at the same time: each run holds all of them, on the GPU that makes it.
void addTheStatesOfTheRuns(const LyapunovPlan& plan, Estimate& result) {
    for (const int gpu : result.runGpus) useOf(result.gpus, gpu).measurementBytes += plan.statesHeld() * result.stateBytes;
}

/// @brief Says which states a measurement keeps on the GPUs: those of each run that goes at the same time as others, those of one solver, or those of the engines that share its paths.
void addTheStatesOfTheMeasurement(const LyapunovPlan& plan, Estimate& result) {
    if (!result.runGpus.empty()) addTheStatesOfTheRuns(plan, result);
    else if (result.engineGpus.empty()) addTheStatesOfOneSolver(plan, result);
    else addTheStatesOfTheEngines(plan, result);
}

/// @brief Adds the file that a measurement writes as it goes, Lyapunov.dat, if the configuration has it written.
void addTheProgressFile(const SimulationConfig& config, const LyapunovPlan& plan, Estimate& result) {
    if (!config.writesLyapunovProgress()) return;
    const size_t every = (size_t)config.lyapunovProgressEvery;
    addFiles(result.files, lyapunov_progress::kFileName,
             "the progress of the measurement: at most " + std::to_string(lyapunov_progress::linesOfTheFile(plan, every)) + " lines, one every " + std::to_string(every) + " intervals",
             lyapunov_progress::largestFileBytes(plan, every), 1, false);
}

/// @brief Says what a measurement of the Lyapunov exponents needs: its steps, and the states that it keeps on the GPUs, and the file of its progress, if it writes one.
void addWhatAMeasurementNeeds(const SimulationConfig& config, uint64_t bytesPerNumber, Estimate& result) {
    const LyapunovPlan plan = LyapunovPlan::from(config);
    result.measurement = plan;
    result.steps = (long long)plan.solverStepsOn(result.engines());
    result.stateBytes = stateBytesOf(config, bytesPerNumber);
    addTheStatesOfTheMeasurement(plan, result);
    addTheProgressFile(config, plan, result);
}

} // namespace

namespace {

/// @brief Says what each GPU holds when the engines of a measurement are on them, which needs no copy of another GPU's fields.
void addTheGpusOfTheEngines(const SimulationConfig& config, uint64_t bytesPerNumber, Estimate& result) {
    result.engineGpus = *config.lyapunov.gpuOfEachEngine;
    result.gpus = gpuUsesOfSolvers(config, result.engineGpus, "engine", bytesPerNumber);
}

/// @brief Says what each GPU holds when runs go at the same time on the GPUs that the file lists, each a complete solver with every field on its GPU, which needs no copy of another GPU's fields.
void addTheGpusOfTheRuns(const SimulationConfig& config, uint64_t bytesPerNumber, Estimate& result) {
    result.runGpus = *config.gpuOfEachRunAtTheSameTime;
    result.gpus = gpuUsesOfSolvers(config, result.runGpus, "run worker", bytesPerNumber);
}

/// @brief Says what each GPU holds when one solver is spread over them, with the copies of other GPUs' fields that it may need.
void addTheGpusOfOneSolver(const SimulationConfig& config, uint64_t bytesPerNumber, Estimate& result) {
    result.gpus = gpuUses(config, bytesPerNumber);
    addCopyBytes(config, bytesPerNumber, result.gpus);
}

/// @brief Says what each GPU holds: what the runs on it hold, for a file that lists the GPU of each run that goes at the same time; what the engines on it hold, for a measurement that lists the
/// GPU of each engine; what the solver's fields on it hold, otherwise.
void addTheGpus(const SimulationConfig& config, uint64_t bytesPerNumber, Estimate& result) {
    if (config.gpuOfEachRunAtTheSameTime) addTheGpusOfTheRuns(config, bytesPerNumber, result);
    else if (config.measuresLyapunovExponents() && config.lyapunov.gpuOfEachEngine) addTheGpusOfTheEngines(config, bytesPerNumber, result);
    else addTheGpusOfOneSolver(config, bytesPerNumber, result);
}

/// @brief Says what the file asks the program to do needs beyond the fields: the files that a run writes, or the states that a measurement of the Lyapunov exponents keeps.
void addWhatTheWorkNeeds(const SimulationConfig& config, uint64_t bytesPerNumber, Estimate& result) {
    if (config.measuresLyapunovExponents()) addWhatAMeasurementNeeds(config, bytesPerNumber, result);
    else addWhatARunWrites(config, bytesPerNumber, result);
}

} // namespace

namespace {

/// @return How many bytes a number of the configuration's precision takes.
uint64_t bytesPerNumberOf(const SimulationConfig& config) { return config.precision == Precision::Single ? sizeof(float) : sizeof(double); }

/// @return What the configuration says outright and the GPUs that it puts its fields, engines or runs on, and nothing of what the work needs. It plans no measurement, so it can be asked of the
/// configuration of a solver that a measurement makes for a stretch of its own, such as its start-up, which is no whole measurement.
Estimate placementOf(const SimulationConfig& config) {
    Estimate result = whatTheConfigurationSays(config);
    addTheGpus(config, bytesPerNumberOf(config), result);
    return result;
}

} // namespace

Estimate estimate(const SimulationConfig& config) {
    Estimate result = placementOf(config);
    addWhatTheWorkNeeds(config, bytesPerNumberOf(config), result);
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

namespace {

/// @return What the configuration puts on the GPUs that it names: "runs" for runs that go at the same time, "engines" for the engines of a measurement, and "fields" otherwise.
std::string whatTheConfigurationPuts(const Estimate& estimate) {
    if (!estimate.runGpus.empty()) return "runs";
    return estimate.engineGpus.empty() ? "fields" : "engines";
}

/// @return What to change when a GPU that the configuration puts fields, engines or runs on is lacking.
std::string whatToChangeForALackingGpu(const Estimate& estimate) {
    if (!estimate.runGpus.empty() || !estimate.engineGpus.empty()) return std::string("Set ") + kUseGpusSetting + " to GPUs that this computer has.";
    return "Set gpu_index_that_holds_and_solves_this_field in each of those gpu sections to a GPU that this computer has.";
}

} // namespace

std::string lackingGpusMessage(const Estimate& estimate, int gpuCount) {
    std::vector<std::string> lacking;
    for (const GpuUse& gpu : estimate.gpus) {
        if (gpu.device < gpuCount) continue;
        std::string holds;
        for (const std::string& section : gpu.holds) holds += (holds.empty() ? "" : ", ") + section;
        lacking.push_back("GPU " + std::to_string(gpu.device) + " (" + holds + ")");
    }
    if (lacking.empty()) return "";
    const std::string has = gpuCount == 0 ? "no CUDA GPU" : (gpuCount == 1 ? "1 GPU, numbered 0" : std::to_string(gpuCount) + " GPUs, numbered 0 to " + std::to_string(gpuCount - 1));
    return "The configuration puts " + whatTheConfigurationPuts(estimate) + " on " + plain_text::listedWithAnd(lacking) + ", and this computer has " + has + ". " + whatToChangeForALackingGpu(estimate);
}

std::string lackingGpusMessage(const SimulationConfig& config) { return lackingGpusMessage(placementOf(config), countGpus()); }

void requireTheGpus(const SimulationConfig& config) {
    const std::string lacking = lackingGpusMessage(config);
    if (!lacking.empty()) throw std::runtime_error(lacking);
}

std::string startUpSentence(const StartUpUse& startUp, const std::string& whatDoesNotCountIt) {
    if (startUp.steps == 0) return "";
    return " The start-up takes " + std::to_string(startUp.steps) + " more steps, of " + shortNumber(startUp.timeStep) + " each (numerics.start_up_time_step_size), which cover the simulated time " + shortNumber(startUp.duration) +
           " (numerics.start_up_total_time); " + whatDoesNotCountIt + " does not count them.";
}

namespace {

/// @return Who takes the steps that the estimate counts: the program; the busiest GPU, where runs go at the same time on several; or, for a measurement that several engines share, the busiest
/// engine, whose steps are counted.
std::string whoTakesTheSteps(const Estimate& estimate) {
    if (estimate.engines() > 1) return "the busiest engine";
    return estimate.workers() > 1 ? "the busiest GPU" : "the program";
}

/// @return The sentence on how many steps all the runs take, when the file asks for several, with a space before it; otherwise nothing.
std::string stepsOfAllTheRuns(const Estimate& estimate) {
    if (estimate.runs <= 1) return "";
    return " The file asks for " + describeTheRuns(estimate) + ", so " + whoTakesTheSteps(estimate) + " takes " + (estimate.measurement && !estimate.measurement->settling ? "" : "up to ") +
           std::to_string((long long)estimate.runsInARow() * estimate.steps) + " in all.";
}

/// @return The part of the sentence on a measurement's steps that says where the number comes from: the warm-up, and the paths of every interval.
std::string whereTheStepsOfAMeasurementComeFrom(const LyapunovPlan& plan) {
    return std::to_string(plan.warmupSteps) + " of warm-up (lyapunov_exponents.warm_up_time_steps_before_measuring) and then " + std::to_string(plan.numExponents) +
           " + 1 paths (the flow, and a perturbed copy of it for each of lyapunov_exponents.number_of_exponents_to_find) times " + plan.atMostIfItMayEndEarly() + std::to_string(plan.numIntervals) +
           " intervals times " + std::to_string(plan.stepsPerInterval) + " steps";
}

/// @return The sentence on how the paths are shared between more engines than one, which it names, with a space before it, and the steps that the busiest engine takes in a row; nothing for one solver.
std::string enginesSharePathsSentence(const Estimate& estimate) {
    if (estimate.engines() < 2) return "";
    const size_t paths = estimate.measurement->numExponents + 1, engines = estimate.engines();
    return " They are shared between " + std::to_string(engines) + " engines, a complete solver on each GPU that " + kUseGpusSetting + " lists, which step at the same time: the busiest has " +
           std::to_string(engine_shares::mostPathsOfAnEngine(paths, engines)) + " of the " + std::to_string(paths) + " paths of every interval, so the measurement takes as long as " +
           std::to_string(estimate.steps) + " steps in a row.";
}

/// @return The sentence on paths that do not divide evenly between the engines, with a space before it; nothing when they do, and for one solver.
std::string unequalSharesSentence(const Estimate& estimate) {
    const size_t paths = estimate.measurement->numExponents + 1, engines = estimate.engines();
    if (engines < 2 || engine_shares::divideEvenly(paths, engines)) return "";
    return " " + std::to_string(paths) + " paths do not divide evenly between " + std::to_string(engines) + " engines, so an engine with fewer waits for the busiest at the end of every interval: "
           "a number of exponents that makes the paths a multiple of the engines keeps every engine busy.";
}

/// @return The sentence on the warm-up steps that are taken in single precision, with a space before it; nothing for a measurement that takes none.
std::string singlePrecisionWarmUpSentence(const LyapunovPlan& plan) {
    if (plan.singlePrecisionWarmupSteps == 0) return "";
    return " The first " + std::to_string(plan.singlePrecisionWarmupSteps) + " of the warm-up steps are taken in single precision (lyapunov_exponents.warm_up_time_steps_taken_in_single_precision), "
           "which takes less time for each, and the other " + std::to_string(plan.warmupStepsInThePrecisionOfTheRun()) + " and the measurement in double precision.";
}

/// @return The sentence that says how many steps a measurement of the Lyapunov exponents takes, where the number comes from, how the engines share them if there are several, and the simulated time that the exponents are averaged over.
std::string measurementStepsSentence(const Estimate& estimate) {
    const LyapunovPlan& plan = *estimate.measurement;
    return "Time steps: " + plan.atMostIfItMayEndEarly() + std::to_string(plan.solverSteps()) + " steps of the solver" + (estimate.engines() > 1 ? " in all" : "") + ", which are " +
           whereTheStepsOfAMeasurementComeFrom(plan) + "." + plan.endsSoonerSentence() + singlePrecisionWarmUpSentence(plan) + enginesSharePathsSentence(estimate) + unequalSharesSentence(estimate) +
           " The exponents are averaged over the simulated time of the intervals, " + plan.atMostIfItMayEndEarly() + shortNumber((double)(plan.numIntervals * plan.stepsPerInterval) * estimate.timeStep) + "." +
           startUpSentence(estimate.startUp, "lyapunov_exponents.warm_up_time_steps_before_measuring") + stepsOfAllTheRuns(estimate) +
           " How long the steps take depends on the GPU and the grid, which the settings do not say.";
}

/// @return The sentence that says how many steps a run takes and where the number comes from.
std::string runStepsSentence(const Estimate& estimate) {
    std::ostringstream text;
    text << "Time steps: at most " << estimate.steps << " (numerics.total_time " << shortNumber(estimate.runDuration) << " divided by numerics.time_step_size "
         << shortNumber(estimate.timeStep) << "), fewer if every residual falls below numerics.stop_early_when_largest_residual_is_below first." << startUpSentence(estimate.startUp, "numerics.total_time")
         << stepsOfAllTheRuns(estimate) << " " << "How long they take depends on the GPU and the grid, which the settings do not say.";
    return text.str();
}

/// @return The sentence that says how many steps there are and where the number comes from.
std::string stepsSentence(const Estimate& estimate) { return estimate.measurement ? measurementStepsSentence(estimate) : runStepsSentence(estimate); }

/// @return What to do about fields on a GPU that is too small: move any of them to a GPU with room for a run, and all of them to one GPU for a measurement, which keeps every field on one, or the
/// engines to GPUs with room, or the runs that go at the same time.
std::string movingFieldsAdvice(const Estimate& estimate) {
    if (!estimate.runGpus.empty())
        return std::string("list GPUs with room in ") + kUseGpusSetting + ", which makes a complete run on each, and list a GPU only as often as it has room for runs";
    if (!estimate.engineGpus.empty()) return std::string("list GPUs with room in ") + kUseGpusSetting + ", which puts a complete solver on each";
    if (estimate.measurement) return "put every field on one GPU with room, by giving each gpu_index_that_holds_and_solves_this_field setting of the gpu sections the same value";
    return "move fields to a GPU with room with the gpu_index_that_holds_and_solves_this_field settings of the gpu sections";
}

/// @return The advice that follows a GPU that is too small for what it holds.
std::string advice(const Estimate& estimate) {
    std::string text = "To make it fit: use a coarser grid, or " + movingFieldsAdvice(estimate);
    if (estimate.measurement) text += ", or ask for fewer exponents with lyapunov_exponents.number_of_exponents_to_find, each of which holds two states";
    if (estimate.precision == Precision::Double) text += ", or set numerics.floating_point_precision to single, which halves the memory";
    return text + ".";
}

/// @return Whether the estimate counts copies of other GPUs' fields: when they are asked for, and when "automatic" finds that the GPUs cannot read each other (unknown counts as they can).
bool countsCopies(const Estimate& estimate, const MachineResources& machine) {
    if (estimate.gpus.size() < 2 || !estimate.engineGpus.empty() || !estimate.runGpus.empty()) return false;
    return copiesFields(estimate.sharing, machine.gpusReadEachOther.value_or(true));
}

} // namespace

uint64_t gpuBytesNeeded(const Estimate& estimate, const GpuUse& use, const MachineResources& machine) {
    return countsCopies(estimate, machine) ? use.totalWithCopies() : use.total();
}

namespace {

/// @return What to say of a GPU that this computer says nothing of: that it has fewer GPUs, or did not say how much is free; empty if it has no GPU at all.
std::string gpuNotSaidSentence(const MachineResources& machine, int device) {
    if (machine.gpuCount == 0) return "";
    if (device >= machine.gpuCount) return plain_text::textOf("This computer has ", machine.gpuCount, machine.gpuCount == 1 ? " GPU" : " GPUs", ", so GPU ", device, " cannot be checked here.");
    return plain_text::textOf("This computer did not say how much memory its GPU ", device, " has free.");
}

/// @return Whether the `needed` bytes fit in `gpu`, in a sentence that adds the advice for a GPU that is too small, and a warning for one that is nearly full.
std::string fitSentence(const Estimate& estimate, uint64_t needed, const GpuMemory& gpu) {
    if (needed > gpu.freeBytes) return "the " + kindOfWork(estimate) + " does NOT fit. " + advice(estimate);
    if (needed * 10 > gpu.freeBytes * 9) return "it fits, but with less than a tenth to spare, and CUDA's own memory is not counted.";
    return "it fits.";
}

/// @return What this computer's answer about one GPU says, in a sentence; empty if there is nothing to say because it has no GPU at all.
std::string gpuVerdict(const Estimate& estimate, const GpuUse& use, const MachineResources& machine) {
    const GpuMemory* found = machine.gpuNumbered(use.device);
    if (!found) return gpuNotSaidSentence(machine, use.device);
    return plain_text::textOf("This computer's GPU ", use.device, found->name.empty() ? "" : " (" + found->name + ")", " has ", humanBytes(found->freeBytes), " free of ",
                              humanBytes(found->totalBytes), ": ") + fitSentence(estimate, gpuBytesNeeded(estimate, use, machine), *found);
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

/// @return The kinds of memory that only some GPUs hold, each after a comma: the accumulators of the time averages, the states of a measurement, and copies of other GPUs' fields.
std::string optionalKindsOfMemory(const GpuUse& gpu, bool copies) {
    return (gpu.averageBytes > 0 ? ", time averages " + humanBytes(gpu.averageBytes) : "") +
           (gpu.measurementBytes > 0 ? ", the states of the measurement " + humanBytes(gpu.measurementBytes) : "") +
           (copies ? ", copies of the other GPUs' fields " + humanBytes(gpu.copyBytes) : "");
}

/// @return The sentence about one GPU: what it needs, of what, which fields it holds, and whether this computer's GPU has room.
std::string gpuSentence(const Estimate& estimate, const GpuUse& gpu, const MachineResources& machine) {
    const bool copies = countsCopies(estimate, machine);
    std::string sentence = humanBytes(copies ? gpu.totalWithCopies() : gpu.total()) + " (fields " + humanBytes(gpu.fieldBytes) + ", solver matrices " + humanBytes(gpu.solverBytes) +
                           ", mesh " + humanBytes(gpu.meshBytes) + optionalKindsOfMemory(gpu, copies) + ") holding " + plain_text::commaSeparated(gpu.holds) + ".";
    const std::string verdict = gpuVerdict(estimate, gpu, machine);
    return verdict.empty() ? sentence : sentence + "\n\n" + verdict;
}

/// @return The length of the longest of `texts`.
size_t widthOfLongest(const std::vector<std::string>& texts) {
    size_t width = 0;
    for (const std::string& text : texts) width = std::max(width, text.size());
    return width;
}

/// @return The label of each GPU of the estimate, such as "GPU 1: ".
std::vector<std::string> gpuLabels(const Estimate& estimate) {
    std::vector<std::string> labels;
    for (const GpuUse& gpu : estimate.gpus) labels.push_back("GPU " + std::to_string(gpu.device) + ": ");
    return labels;
}

/// @return The line that heads the memory of the GPUs: the precision and the grid.
std::string gpuMemoryHeading(const Estimate& estimate, const std::string& indent) {
    return plain_text::textOf(indent, "GPU memory, in ", precisionName(estimate.precision), " precision on a grid of ", plain_text::countsText(estimate.intervals, " x "),
                              " intervals:\n");
}

/// @return The paragraph that says that whether the work fits was not checked, for a computer that has no GPU to ask about; nothing for one that has.
std::string noGpuText(const Estimate& estimate, const MachineResources& machine, const std::string& deeper) {
    if (machine.gpuCount != 0) return "";
    return config_schema::wrapText("No CUDA GPU was found on this computer, or CUDA could not be asked, so whether the " + kindOfWork(estimate) + " fits was not checked.", 100, deeper);
}

/// @return The paragraph on the memory that the estimate does not count.
std::string notCountedOnTheGpusText(const std::string& deeper) {
    return config_schema::wrapText("Not counted: the memory that CUDA and its libraries keep on each GPU for themselves, usually a few hundred MiB, which nvidia-smi includes, "
                                   "and the little more that building each solver needs for a moment.", 100, deeper) + "\n";
}

/// @return The part of the report about the memory of the GPUs, with the note of what is not counted.
std::string gpuMemoryText(const Estimate& estimate, const MachineResources& machine, const std::string& indent, const std::string& deeper) {
    const std::vector<std::string> labels = gpuLabels(estimate);
    std::string text = gpuMemoryHeading(estimate, indent);
    for (size_t i = 0; i < labels.size(); ++i) text += hanging(labels[i], widthOfLongest(labels), gpuSentence(estimate, estimate.gpus[i], machine), deeper);
    return text + noGpuText(estimate, machine, deeper) + notCountedOnTheGpusText(deeper);
}

/**
 * @return The sentence on the computer memory that the flow takes when the warm-up steps in single precision end, with a space before it: it comes down from the GPU in single precision and is held
 * again in double precision, which is the precision of a run that has such steps, both at once. Nothing for a measurement that takes none.
 */
std::string singlePrecisionHostMemorySentence(const Estimate& estimate) {
    if (estimate.measurement->singlePrecisionWarmupSteps == 0) return "";
    return " Not counted: when the steps in single precision end, the flow is in the computer in single precision and in double precision at once, which takes " +
           humanBytes(estimate.stateBytes + estimate.stateBytes / 2) + ".";
}

/// @return The paragraph about the computer's memory of a measurement of the Lyapunov exponents, which writes no checkpoint.
std::string measurementHostMemoryText(const Estimate& estimate, const std::string& indent) {
    return config_schema::wrapText("Computer memory: nothing is counted, because a measurement writes no checkpoint, which is what takes the computer's memory in a run. "
                                   "Not counted: reading a restart file or an initial-fields file, which holds the arrays it reads for a moment." + singlePrecisionHostMemorySentence(estimate), 100, indent) + "\n";
}

/// @return What to say of `needed` bytes of something that `available` bytes are free of: "enough." or "that is NOT enough."
std::string enoughSentence(uint64_t needed, uint64_t available) { return needed > available ? "that is NOT enough." : "enough."; }

/// @return The sentence that says how much memory the computer has available and whether the run needs more; nothing if that is not known.
std::string hostMemoryAvailableText(const Estimate& estimate, const MachineResources& machine) {
    if (!machine.hostAvailableBytes) return "";
    return " This computer has " + humanBytes(*machine.hostAvailableBytes) + " available: " + enoughSentence(estimate.hostBytes, *machine.hostAvailableBytes);
}

/// @return The sentence that says the memory is for several runs that go at the same time; nothing for runs that go one after the other.
std::string hostMemoryOfRunsAtTheSameTimeText(const Estimate& estimate) {
    if (estimate.workers() <= 1) return "";
    return " That is for the " + std::to_string(estimate.workers()) + " runs that go at the same time, which may all write a checkpoint at once.";
}

/// @return The paragraph about the computer's memory of a run.
std::string runHostMemoryText(const Estimate& estimate, const MachineResources& machine, const std::string& indent) {
    const std::string host = "Computer memory: at most " + humanBytes(estimate.hostBytes) + ", at the moment a checkpoint is written and the flow comes down from the GPUs." +
                             hostMemoryAvailableText(estimate, machine) + hostMemoryOfRunsAtTheSameTimeText(estimate) +
                             " Not counted: reading a restart file or an initial-fields file, which holds the arrays it reads for a moment.";
    return config_schema::wrapText(host, 100, indent) + "\n";
}

/// @return The paragraph about the computer's memory.
std::string hostMemoryText(const Estimate& estimate, const MachineResources& machine, const std::string& indent) {
    return estimate.measurement ? measurementHostMemoryText(estimate, indent) : runHostMemoryText(estimate, machine, indent);
}

/// @return The sentence on what the files take at the end: of the run or measurement, or of each and of all of them when the file asks for several.
std::string filesTakeSentence(const Estimate& estimate) {
    const std::string kind = kindOfWork(estimate);
    if (estimate.runs <= 1) return "At the end of the " + kind + " the files take " + humanBytes(estimate.filesBytes()) + ".";
    return "At the end of each " + kind + " the files take " + humanBytes(estimate.filesBytes()) + ", and those of the " + std::to_string(estimate.runs) +
           " " + kind + "s, which have a folder each, take " + humanBytes(estimate.allFilesBytes()) + ".";
}

/// @return The size of a kind of file as the list of files shows it, with "up to" before a size that is an upper bound.
std::string sizeShown(const FileUse& file) { return (file.isExact ? "" : "up to ") + humanBytes(file.total()); }

/// @return The list of the files of a run, one kind to a paragraph, each after its size, with the sizes lined up at their right ends.
std::string fileListText(const Estimate& estimate, const std::string& deeper) {
    std::vector<std::string> sizes;
    for (const FileUse& file : estimate.files) sizes.push_back(sizeShown(file));
    const size_t sizeWidth = widthOfLongest(sizes);
    std::string list;
    for (size_t i = 0; i < sizes.size(); ++i)
        list += hanging(std::string(sizeWidth - sizes[i].size(), ' ') + sizes[i] + "  ", sizeWidth + 2, fileDescription(estimate.files[i]), deeper);
    return list;
}

/// @return The sentence on whether the computer's disk has room for what the estimate needs of it, with a space before it; nothing if that is not known.
std::string diskFreeSentence(const Estimate& estimate, const MachineResources& machine) {
    if (!machine.diskFreeBytes) return "";
    return " The disk of " + machine.diskFolder + " has " + humanBytes(*machine.diskFreeBytes) + " free: " + enoughSentence(estimate.diskBytes(), *machine.diskFreeBytes);
}

/// @return The sentence on what the files and the replaced checkpoint take at most, and whether the computer's disk has room for it, if that is known.
std::string diskSentence(const Estimate& estimate, const MachineResources& machine) {
    return filesTakeSentence(estimate) + " A checkpoint is written beside the one it replaces, so " + humanBytes(estimate.replacementBytesAtOnce()) + " more is in use for a moment: " +
           humanBytes(estimate.diskBytes()) + " must be free." + diskFreeSentence(estimate, machine);
}

/// @return The list of files of a run, each with its size, and the sentence about the disk.
std::string runDiskText(const Estimate& estimate, const MachineResources& machine, const std::string& indent, const std::string& deeper) {
    return config_schema::wrapText("Disk space for the files in a new folder, output_<i>, in the folder the program is run from:", 100, indent) + fileListText(estimate, deeper) +
           config_schema::wrapText(diskSentence(estimate, machine), 100, deeper);
}

/// @return The list of the files of a measurement that writes its progress, which is one, and the sentence about the disk.
std::string measurementFilesDiskText(const Estimate& estimate, const MachineResources& machine, const std::string& indent, const std::string& deeper) {
    return config_schema::wrapText("Disk space for the progress of each measurement, in a new folder, output_<i>, in the folder the program is run from:", 100, indent) + fileListText(estimate, deeper) +
           config_schema::wrapText(filesTakeSentence(estimate) + diskFreeSentence(estimate, machine), 100, deeper);
}

/// @return The paragraph about the disk of a measurement: its progress file and what it takes, or, for one that writes none, that it takes no disk.
std::string measurementDiskText(const Estimate& estimate, const MachineResources& machine, const std::string& indent, const std::string& deeper) {
    if (!estimate.files.empty()) return measurementFilesDiskText(estimate, machine, indent, deeper);
    return config_schema::wrapText("Disk space: none. A measurement of the Lyapunov exponents that writes no progress file writes no file and makes no folder.", 100, indent);
}

/// @return The list of files, each with its size, and the sentence about the disk.
std::string diskText(const Estimate& estimate, const MachineResources& machine, const std::string& indent, const std::string& deeper) {
    return estimate.measurement ? measurementDiskText(estimate, machine, indent, deeper) : runDiskText(estimate, machine, indent, deeper);
}

} // namespace

std::string kindOfWork(const Estimate& estimate) { return estimate.measurement ? "measurement" : "run"; }

std::string describeTheRuns(const Estimate& estimate) {
    return run_words::describe({(size_t)estimate.runs, estimate.sweepPoints, estimate.runsAtEachPoint, estimate.runGpus});
}

namespace {

/// @return The line that heads the report of what a run or a measurement needs, which says what the estimate is of.
std::string headOfTheEstimate(const Estimate& estimate) {
    const std::string what = estimate.measurement ? "this measurement of the Lyapunov exponents" : "this run";
    return "\n" + config_schema::wrapText("What " + what + " will need, worked out from the settings alone (nothing was run):", 100, "") + "\n";
}

} // namespace

namespace {

/// @return What to say of GPU `use`, if this computer's GPU of that number has less free than the work needs on it: how much it has and how much the work needs; nothing if it has room, or
/// the computer did not say.
std::string tooSmallSentence(const Estimate& estimate, const GpuUse& use, const MachineResources& machine) {
    const GpuMemory* found = machine.gpuNumbered(use.device);
    const uint64_t needed = gpuBytesNeeded(estimate, use, machine);
    if (!found || needed <= found->freeBytes) return "";
    return plain_text::textOf("This computer's GPU ", use.device, " has ", humanBytes(found->freeBytes), " free, and the ", kindOfWork(estimate), " needs ", humanBytes(needed), " on it. ", advice(estimate));
}

/// @return What to say of the GPUs of this computer that are short of what the work needs on them, each in a sentence; nothing if they all have room.
std::string tooSmallGpusMessage(const Estimate& estimate, const MachineResources& machine) {
    std::string message;
    for (const GpuUse& use : estimate.gpus) {
        const std::string sentence = tooSmallSentence(estimate, use, machine);
        if (!sentence.empty()) message += (message.empty() ? "" : " ") + sentence;
    }
    return message;
}

/// @return What to say if the computer's own memory is short of what a run needs at the most; nothing if it has enough, or did not say.
std::string tooLittleComputerMemoryMessage(const Estimate& estimate, const MachineResources& machine) {
    if (!machine.hostAvailableBytes || estimate.hostBytes <= *machine.hostAvailableBytes) return "";
    return "This computer has " + humanBytes(*machine.hostAvailableBytes) + " of memory available, and the run needs up to " + humanBytes(estimate.hostBytes) + " of it while a checkpoint is written.";
}

} // namespace

std::string whyItCannotBeTimed(const Estimate& estimate, const MachineResources& machine) {
    const std::string lacking = lackingGpusMessage(estimate, machine.gpuCount);
    if (!lacking.empty()) return lacking;
    const std::string tooSmall = tooSmallGpusMessage(estimate, machine);
    return tooSmall.empty() ? tooLittleComputerMemoryMessage(estimate, machine) : tooSmall;
}

std::string whyItCannotBeTimed(const SimulationConfig& config) { return whyItCannotBeTimed(estimate(config), readMachineResources(config)); }

std::string render(const Estimate& estimate, const MachineResources& machine) {
    const std::string indent = "  ", deeper = "    ";
    return headOfTheEstimate(estimate) + config_schema::wrapText(stepsSentence(estimate), 100, indent) + "\n" + gpuMemoryText(estimate, machine, indent, deeper) +
           hostMemoryText(estimate, machine, indent) + diskText(estimate, machine, indent, deeper);
}

} // namespace resource_estimate
