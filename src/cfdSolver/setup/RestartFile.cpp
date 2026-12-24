/**
 * @file RestartFile.cpp
 * @ingroup cfd_solver
 * @brief Implementation of RestartFile.
 */

#include "RestartFile.h"

#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <type_traits>

#include "CheckpointIO.h"
#include "ConvDdd.h"
#include "GhostLayers.h"
#include "GridInterpolation.h"
#include "Mesh.h"
#include "../config/PlainText.h"

namespace {

using plain_text::gridName;
using plain_text::numberText;

/// @return `field` with its numbers as `To`; moved rather than copied when they already are double.
template<typename To>
HostField<To> inPrecision(HostField<double> field) {
    if constexpr (std::is_same_v<To, double>) return field;
    else return field.template convertedTo<To>();
}

/// What the original solver's Conv.ddd is called in the notes.
const std::string kConvDddKind = "the original solver's Conv.ddd, with double precision numbers";

/// @return The flow with every array's wall layers taken off and its numbers as `To`.
template<typename To>
HostFlow<To> withoutWalls(const HostFlow<double>& padded) {
    return {ghost_layers::withoutWalls<To>(padded.temperature),
            {ghost_layers::withoutWalls<To>(padded.velocity[0]), ghost_layers::withoutWalls<To>(padded.velocity[1]),
             ghost_layers::withoutWalls<To>(padded.velocity[2])}};
}

/// @return The flow, given inside the walls, with the wall layers of the original's arrays.
HostFlow<double> withWalls(const HostFlow<double>& interior, const WallBoundaries& temperatureBoundaries) {
    return {ghost_layers::temperatureWithWalls(interior.temperature, temperatureBoundaries),
            {ghost_layers::velocityWithWalls(interior.velocity[0]), ghost_layers::velocityWithWalls(interior.velocity[1]),
             ghost_layers::velocityWithWalls(interior.velocity[2])}};
}

/// @brief The current level of a file's flow with its wall layers, in double precision: what the interpolation reads.
struct FileFlow {
    HostFlow<double> currentWithWalls; ///< Temperature and velocity, with the wall layers of the original's arrays.
    HostField<double> pressure;        ///< Pressure at the cell centres.
};

/// @return `config` with its grid replaced by `intervals`.
SimulationConfig withGrid(SimulationConfig config, const XYZ<int>& intervals) {
    config.gridIntervals = intervals;
    return config;
}

/// @brief The grid and the mesh of a file's flow and those of the run, which the interpolation of every array needs.
struct FileAndRunGrids {
    /**
     * @param config The run's configuration; its grid, cavity ratios and mesh settings give both grids.
     * @param fileIntervals The file's grid.
     */
    FileAndRunGrids(const SimulationConfig& config, const XYZ<int>& fileIntervals)
        : fileGrid(fileIntervals), runGrid(config), fileMesh(Mesh<double>::generate(withGrid(config, fileIntervals))), runMesh(Mesh<double>::generate(config)) {}

    /**
     * @tparam Real Floating-point type of the run.
     * @param quantity What the field holds.
     * @param field A field of the file's flow, in double precision.
     * @return The field interpolated onto the run's grid, with its numbers as `Real`.
     */
    template<typename Real>
    HostField<Real> onto(grid_interpolation::Quantity quantity, const HostField<double>& field) const {
        return inPrecision<Real>(grid_interpolation::interpolate(quantity, field, fileGrid, fileMesh, runGrid, runMesh));
    }

    StaggeredGrid fileGrid;  ///< The grid the file was written for.
    StaggeredGrid runGrid;   ///< The grid of the run.
    Mesh<double> fileMesh;   ///< The mesh of the file's grid.
    Mesh<double> runMesh;    ///< The mesh of the run's grid.
};

/// @return The temperature and the velocity of the file's flow, interpolated onto the run's grid.
template<typename Real>
HostFlow<Real> interpolatedFlow(const HostFlow<double>& flow, const FileAndRunGrids& grids) {
    using grid_interpolation::Quantity;
    return {grids.onto<Real>(Quantity::Temperature, flow.temperature),
            {grids.onto<Real>(Quantity::VelocityX, flow.velocity[0]), grids.onto<Real>(Quantity::VelocityY, flow.velocity[1]),
             grids.onto<Real>(Quantity::VelocityZ, flow.velocity[2])}};
}

/// @return The notes that say that the flow was interpolated onto the run's grid, and what that did to the old level and the clock.
std::vector<std::string> interpolationNotes(const XYZ<int>& fileIntervals, const XYZ<int>& runIntervals, const std::string& fileName) {
    return {" The file's grid, " + gridName(fileIntervals) + ", is not this run's, " + gridName(runIntervals) +
                ": the flow is interpolated onto this run's grid, as the original's Mesh_Intrp does. This assumes the run that wrote " + fileName +
                " used the same cavity ratios and mesh settings as this one.",
            " The old time level is set equal to the current one and the clock starts at 0, as Mesh_Intrp leaves the file it writes."};
}

/**
 * @brief Interpolates the current level of a flow from the file's grid onto the run's, and starts the clock at 0 with no old level.
 * @tparam Real Floating-point type of the run.
 * @param source The file's flow.
 * @param fileIntervals The file's grid.
 * @param config The run's configuration; its grid, cavity ratios and mesh settings give both grids.
 * @param fileName What to call the file in the notes.
 * @return The flow on the run's grid.
 */
template<typename Real>
RestartData<Real> interpolatedOntoRunsGrid(const FileFlow& source, const XYZ<int>& fileIntervals, const SimulationConfig& config, const std::string& fileName) {
    const FileAndRunGrids grids(config, fileIntervals);
    return {interpolatedFlow<Real>(source.currentWithWalls, grids), grids.onto<Real>(grid_interpolation::Quantity::Pressure, source.pressure), std::nullopt, Real(0),
            interpolationNotes(fileIntervals, grids.runGrid.intervals, fileName)};
}

/// @return The note that says which file the initial values are read from, and what kind of file it is.
std::string readFromNote(const std::string& path, const std::string& kind) { return " Initial values are read from " + path + ", " + kind + "."; }

/// @return The error for a file whose grid differs from the run's when interpolation is not allowed.
std::runtime_error gridMismatch(const std::string& path, const XYZ<int>& fileIntervals, const XYZ<int>& runIntervals) {
    return std::runtime_error("restart: " + path + " was written for a " + gridName(fileIntervals) + " grid, but this run's grid is " + gridName(runIntervals) +
                              ". To resume from it anyway, set restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs to true: the flow is then "
                              "interpolated onto this run's grid, as the original's Mesh_Intrp program does. Otherwise set the three "
                              "grid.number_of_grid_intervals_along_* settings to the file's grid.");
}

/// @brief Throws the error of a grid that differs from the run's unless the configuration allows the file's flow to be interpolated onto the run's grid.
void requireInterpolationAllowed(const std::string& path, const XYZ<int>& fileIntervals, const SimulationConfig& config) {
    if (!config.interpolateRestartOntoThisGrid) throw gridMismatch(path, fileIntervals, config.gridIntervals);
}

/**
 * @brief Sets the run's starting clock from the file's, and says what was done.
 * @param result The data being assembled.
 * @param fileClock The clock the file holds.
 * @param fileHasClock Whether the file holds one.
 * @param config The run's configuration.
 */
template<typename Real>
void takeClock(RestartData<Real>& result, double fileClock, bool fileHasClock, const SimulationConfig& config) {
    if (!fileHasClock) result.notes.push_back(" The file holds no clock, so the clock starts at 0, as the original's Init is written to do.");
    result.elapsedTime = config.restartResetClock ? Real(0) : (Real)fileClock;
    result.notes.push_back(config.restartResetClock ? " The clock is set to 0, as restart.reset_clock_to_zero_after_reading asks." : " The clock starts at " + numberText(fileClock) + ".");
}

/**
 * @brief Interpolates a file's flow onto the run's grid, with the note of where the values were read from before the notes of the interpolation.
 * @tparam Real Floating-point type of the run.
 * @param source The file's flow.
 * @param fileIntervals The file's grid.
 * @param config The run's configuration.
 * @param path The file.
 * @param kind What kind of file it is, for the note.
 * @return The flow on the run's grid.
 */
template<typename Real>
RestartData<Real> interpolatedAndNoted(const FileFlow& source, const XYZ<int>& fileIntervals, const SimulationConfig& config, const std::string& path, const std::string& kind) {
    RestartData<Real> result = interpolatedOntoRunsGrid<Real>(source, fileIntervals, config, path);
    result.notes.insert(result.notes.begin(), readFromNote(path, kind));
    return result;
}

/// @return What the checkpoint is, in words: one that this program wrote, and the size of its numbers if the file says it.
std::string checkpointKind(const CheckpointFileInfo& info) {
    const std::string sizeOfNumbers = info.bytesPerNumber == 8 ? ", with double precision numbers" : (info.bytesPerNumber == 4 ? ", with single precision numbers" : "");
    return "a checkpoint written by this program" + sizeOfNumbers;
}

/// @return The checkpoint, which was written for the run's grid, as it is, with the clock that it holds or the one that the configuration asks for.
template<typename Real>
RestartData<Real> checkpointOnTheRunsGrid(const std::string& path, const std::string& kind, const SimulationConfig& config) {
    CheckpointData<Real> data = CheckpointIO::readData<Real>(path, StaggeredGrid(config));
    RestartData<Real> result{std::move(data.current), std::move(data.pressure), std::move(data.old), data.elapsedTime, {readFromNote(path, kind)}};
    takeClock(result, (double)data.elapsedTime, true, config);
    return result;
}

/// @return The checkpoint, which was written for another grid than the run's, interpolated onto the run's grid.
template<typename Real>
RestartData<Real> checkpointOnAnotherGrid(const std::string& path, const std::string& kind, const XYZ<int>& fileIntervals, const SimulationConfig& config) {
    CheckpointData<double> data = CheckpointIO::readDataOfAnyGrid<double>(path);
    const FileFlow source{withWalls(data.current, config.temperatureBoundaries), std::move(data.pressure)};
    return interpolatedAndNoted<Real>(source, fileIntervals, config, path, kind);
}

/**
 * @brief Reads this program's checkpoint.
 * @tparam Real Floating-point type of the run.
 * @param path The file.
 * @param config The run's configuration.
 * @return The flow on the run's grid.
 */
template<typename Real>
RestartData<Real> fromCheckpoint(const std::string& path, const SimulationConfig& config) {
    const CheckpointFileInfo info = CheckpointIO::inspect(path);
    const std::string kind = checkpointKind(info);
    if (sameExtents(info.intervals, config.gridIntervals)) return checkpointOnTheRunsGrid<Real>(path, kind, config);
    requireInterpolationAllowed(path, info.intervals, config);
    return checkpointOnAnotherGrid<Real>(path, kind, info.intervals, config);
}

/// @return The original's Conv.ddd, which was written for the run's grid, as it is, with the clock that it holds or the one that the configuration asks for.
template<typename Real>
RestartData<Real> convDddOnTheRunsGrid(ConvDdd::Contents file, const std::string& path, const SimulationConfig& config) {
    RestartData<Real> result{withoutWalls<Real>(file.current), inPrecision<Real>(std::move(file.pressure)), std::nullopt, Real(0), {readFromNote(path, kConvDddKind)}};
    if (file.old) result.old = withoutWalls<Real>(*file.old);
    else result.notes.push_back(" The file holds no old time level, so the old level is set equal to the current one, as the original's Init is written to do.");
    takeClock(result, file.clock, file.hasClock, config);
    return result;
}

/// @return The original's Conv.ddd, which was written for another grid than the run's, interpolated onto the run's grid; its old level is dropped first, to free its memory.
template<typename Real>
RestartData<Real> convDddOnAnotherGrid(ConvDdd::Contents file, const std::string& path, const SimulationConfig& config) {
    const XYZ<int> fileIntervals = file.intervals;
    file.old.reset();
    const FileFlow source{std::move(file.current), std::move(file.pressure)};
    return interpolatedAndNoted<Real>(source, fileIntervals, config, path, kConvDddKind);
}

/**
 * @brief Reads the original's Conv.ddd.
 * @tparam Real Floating-point type of the run.
 * @param path The file.
 * @param config The run's configuration.
 * @return The flow on the run's grid.
 */
template<typename Real>
RestartData<Real> fromConvDdd(const std::string& path, const SimulationConfig& config) {
    ConvDdd::Contents file = ConvDdd::read(path);
    if (sameExtents(file.intervals, config.gridIntervals)) return convDddOnTheRunsGrid<Real>(std::move(file), path, config);
    requireInterpolationAllowed(path, file.intervals, config);
    return convDddOnAnotherGrid<Real>(std::move(file), path, config);
}

/// @return Whether the file starts with the number that every checkpoint of this program starts with.
bool looksLikeACheckpoint(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("restart: could not open " + path + " to resume from it");
    uint32_t first = 0;
    in.read(reinterpret_cast<char*>(&first), sizeof(first));
    return in && first == kCheckpointMagic;
}

/// @return The error for a file that the configuration says is a checkpoint of this program, and does not start like one.
std::runtime_error notACheckpoint(const std::string& path) {
    return std::runtime_error("restart: restart.restart_file_format says " + path + " is a checkpoint written by this program, but it does not start like one. "
                              "If it is the original solver's Conv.ddd, set the format to \"original_fortran_conv_ddd\", or to \"detect_from_the_file_itself\".");
}

/// @return The error for a file that the configuration says is the original's Conv.ddd, and is a checkpoint of this program.
std::runtime_error notAConvDdd(const std::string& path) {
    return std::runtime_error("restart: restart.restart_file_format says " + path + " is the original solver's Conv.ddd, but it is a checkpoint written by this program. "
                              "Set the format to \"this_programs_checkpoint\", or to \"detect_from_the_file_itself\".");
}

} // namespace

RestartFormat RestartFile::formatOf(const std::string& path, RestartFormat requested) {
    const bool checkpoint = looksLikeACheckpoint(path);
    if (requested == RestartFormat::DetectFromFile) return checkpoint ? RestartFormat::Cfdc : RestartFormat::AlexConvDdd;
    if (requested == RestartFormat::Cfdc && !checkpoint) throw notACheckpoint(path);
    if (requested == RestartFormat::AlexConvDdd && checkpoint) throw notAConvDdd(path);
    return requested;
}

template<typename Real>
RestartData<Real> RestartFile::load(const SimulationConfig& config) {
    if (!config.restartFile) throw std::logic_error("RestartFile::load needs restart.resume_from_this_restart_file to be set");
    const std::string& path = *config.restartFile;
    return formatOf(path, config.restartFormat) == RestartFormat::Cfdc ? fromCheckpoint<Real>(path, config) : fromConvDdd<Real>(path, config);
}

template RestartData<double> RestartFile::load<double>(const SimulationConfig&);
template RestartData<float> RestartFile::load<float>(const SimulationConfig&);
