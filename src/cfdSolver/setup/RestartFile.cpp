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

namespace {

/// @return Whether two grids have the same intervals.
bool sameIntervals(const XYZ<int>& a, const XYZ<int>& b) { return a.x == b.x && a.y == b.y && a.z == b.z; }

/// @return A grid as text, such as "100x80x100".
std::string gridName(const XYZ<int>& intervals) {
    return std::to_string(intervals.x) + "x" + std::to_string(intervals.y) + "x" + std::to_string(intervals.z);
}

/// @return A number as text with up to 15 significant digits.
std::string numberText(double value) {
    char text[64];
    std::snprintf(text, sizeof(text), "%.15g", value);
    return text;
}

/// @return `field` with its numbers as `To`; moved rather than copied when they already are double.
template<typename To>
HostField<To> inPrecision(HostField<double> field) {
    if constexpr (std::is_same_v<To, double>) {
        return field;
    } else {
        HostField<To> converted{std::vector<To>(field.cells.size()), field.extents};
        for (size_t i = 0; i < field.cells.size(); ++i) converted.cells[i] = (To)field.cells[i];
        return converted;
    }
}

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
    using grid_interpolation::Quantity;
    SimulationConfig fileConfig = config;
    fileConfig.gridIntervals = fileIntervals;
    const StaggeredGrid fileGrid(fileIntervals), runGrid(config);
    const Mesh<double> fileMesh = Mesh<double>::generate(fileConfig);
    const Mesh<double> runMesh = Mesh<double>::generate(config);
    const auto onto = [&](Quantity quantity, const HostField<double>& field) {
        return inPrecision<Real>(grid_interpolation::interpolate(quantity, field, fileGrid, fileMesh, runGrid, runMesh));
    };
    HostFlow<Real> current{onto(Quantity::Temperature, source.currentWithWalls.temperature),
                           {onto(Quantity::VelocityX, source.currentWithWalls.velocity[0]), onto(Quantity::VelocityY, source.currentWithWalls.velocity[1]),
                            onto(Quantity::VelocityZ, source.currentWithWalls.velocity[2])}};
    HostField<Real> pressure = onto(Quantity::Pressure, source.pressure);
    RestartData<Real> result{std::move(current), std::move(pressure), std::nullopt, Real(0), {}};
    result.notes.push_back(" The file's grid, " + gridName(fileIntervals) + ", is not this run's, " + gridName(runGrid.intervals) +
                           ": the flow is interpolated onto this run's grid, as the original's Mesh_Intrp does. This assumes the run that wrote " + fileName +
                           " used the same cavity ratios and mesh settings as this one.");
    result.notes.push_back(" The old time level is set equal to the current one and the clock starts at 0, as Mesh_Intrp leaves the file it writes.");
    return result;
}

/**
 * @return The error for a file whose grid differs from the run's when interpolation is not allowed.
 */
std::runtime_error gridMismatch(const std::string& path, const XYZ<int>& fileIntervals, const XYZ<int>& runIntervals) {
    return std::runtime_error("restart: " + path + " was written for a " + gridName(fileIntervals) + " grid, but this run's grid is " + gridName(runIntervals) +
                              ". To resume from it anyway, set restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs to true: the flow is then "
                              "interpolated onto this run's grid, as the original's Mesh_Intrp program does. Otherwise set the three "
                              "grid.number_of_grid_intervals_along_* settings to the file's grid.");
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
    if (config.restartResetClock) {
        result.elapsedTime = Real(0);
        result.notes.push_back(" The clock is set to 0, as restart.reset_clock_to_zero_after_reading asks.");
        return;
    }
    result.elapsedTime = (Real)fileClock;
    result.notes.push_back(" The clock starts at " + numberText(fileClock) + ".");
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
    const StaggeredGrid runGrid(config);
    const std::string kind = std::string("a checkpoint written by this program") +
                             (info.bytesPerNumber == 8 ? ", with double precision numbers" : (info.bytesPerNumber == 4 ? ", with single precision numbers" : ""));
    if (sameIntervals(info.intervals, runGrid.intervals)) {
        CheckpointData<Real> data = CheckpointIO::readData<Real>(path, runGrid);
        RestartData<Real> result{std::move(data.current), std::move(data.pressure), std::move(data.old), data.elapsedTime, {}};
        result.notes.push_back(" Initial values are read from " + path + ", " + kind + ".");
        takeClock(result, (double)data.elapsedTime, true, config);
        return result;
    }
    if (!config.interpolateRestartOntoThisGrid) throw gridMismatch(path, info.intervals, runGrid.intervals);
    const FileFlow source = [&] {
        CheckpointData<double> data = CheckpointIO::readDataOfAnyGrid<double>(path);
        return FileFlow{withWalls(data.current, config.temperatureBoundaries), std::move(data.pressure)};
    }();
    RestartData<Real> result = interpolatedOntoRunsGrid<Real>(source, info.intervals, config, path);
    result.notes.insert(result.notes.begin(), " Initial values are read from " + path + ", " + kind + ".");
    return result;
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
    const StaggeredGrid runGrid(config);
    const std::string kind = "the original solver's Conv.ddd, with double precision numbers";
    if (sameIntervals(file.intervals, runGrid.intervals)) {
        RestartData<Real> result{withoutWalls<Real>(file.current), inPrecision<Real>(std::move(file.pressure)), std::nullopt, Real(0), {}};
        result.notes.push_back(" Initial values are read from " + path + ", " + kind + ".");
        if (file.old) result.old = withoutWalls<Real>(*file.old);
        else result.notes.push_back(" The file holds no old time level, so the old level is set equal to the current one, as the original's Init is written to do.");
        takeClock(result, file.clock, file.hasClock, config);
        return result;
    }
    if (!config.interpolateRestartOntoThisGrid) throw gridMismatch(path, file.intervals, runGrid.intervals);
    const XYZ<int> fileIntervals = file.intervals;
    file.old.reset();
    const FileFlow source{std::move(file.current), std::move(file.pressure)};
    RestartData<Real> result = interpolatedOntoRunsGrid<Real>(source, fileIntervals, config, path);
    result.notes.insert(result.notes.begin(), " Initial values are read from " + path + ", " + kind + ".");
    return result;
}

} // namespace

RestartFormat RestartFile::formatOf(const std::string& path, RestartFormat requested) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("restart: could not open " + path + " to resume from it");
    uint32_t first = 0;
    in.read(reinterpret_cast<char*>(&first), sizeof(first));
    const bool looksLikeCheckpoint = in && first == kCheckpointMagic;
    if (requested == RestartFormat::DetectFromFile) return looksLikeCheckpoint ? RestartFormat::Cfdc : RestartFormat::AlexConvDdd;
    if (requested == RestartFormat::Cfdc && !looksLikeCheckpoint)
        throw std::runtime_error("restart: restart.restart_file_format says " + path + " is a checkpoint written by this program, but it does not start like one. "
                                 "If it is the original solver's Conv.ddd, set the format to \"original_fortran_conv_ddd\", or to \"detect_from_the_file_itself\".");
    if (requested == RestartFormat::AlexConvDdd && looksLikeCheckpoint)
        throw std::runtime_error("restart: restart.restart_file_format says " + path + " is the original solver's Conv.ddd, but it is a checkpoint written by this program. "
                                 "Set the format to \"this_programs_checkpoint\", or to \"detect_from_the_file_itself\".");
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
