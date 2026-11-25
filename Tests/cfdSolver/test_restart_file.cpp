/**
 * @file test_restart_file.cpp
 * @brief GoogleTest verification of RestartFile, which reads whichever restart file a configuration names and puts its flow on the run's grid.
 *
 * Everything here runs on the host. Files are written by CheckpointIO and ConvDdd, whose own
 * tests check their bytes, and read back through RestartFile::load, so these tests check what
 * RestartFile adds: telling the two formats apart, the choice between the file's old time level
 * and none, the clock, the precision conversions, the refusal of another grid, and the
 * interpolation onto the run's grid, which must give what GridInterpolation gives for the same
 * arrays and meshes.
 */
#include <gtest/gtest.h>
#include "setup/RestartFile.h"
#include "setup/CheckpointIO.h"
#include "setup/ConvDdd.h"
#include "setup/GhostLayers.h"
#include "setup/GridInterpolation.h"
#include "setup/Mesh.h"
#include "GoldenSupport.h"
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace {

/// @return The temperature walls of the runs below: Dirichlet along x and Neumann along y and z, as the original's real run has them.
WallBoundaries temperatureWalls() { return WallBoundaries(BoundaryKind::Dirichlet, BoundaryKind::Neumann, BoundaryKind::Neumann); }

/// @return A configuration of a run on a grid of nx by ny by nz intervals that resumes from `file`.
SimulationConfig configFor(int nx, int ny, int nz, const std::string& file) {
    SimulationConfig config;
    config.gridIntervals = XYZ<int>(nx, ny, nz);
    config.temperatureBoundaries = temperatureWalls();
    config.restartFile = file;
    return config;
}

/// @return The grid of nx by ny by nz intervals.
StaggeredGrid gridOf(int nx, int ny, int nz) { return StaggeredGrid(XYZ<int>(nx, ny, nz)); }

/// @return Data whose every value tells which array and which position it belongs to.
template<typename Real>
CheckpointData<Real> patternedData(const StaggeredGrid& grid) {
    CheckpointData<Real> data = CheckpointData<Real>::zeros(grid);
    Real tag = Real(1);
    data.forEachArray([&](const char*, HostField<Real>& array) {
        for (size_t i = 0; i < array.cells.size(); ++i) array.cells[i] = tag + Real(1e-3) * Real(i);
        tag += Real(1);
    });
    data.elapsedTime = Real(123.456);
    return data;
}

/// @return What a runtime_error thrown by `action` says, or an empty string if it throws nothing.
template<typename Action>
std::string errorMessage(Action action) {
    try {
        action();
    } catch (const std::runtime_error& error) {
        return error.what();
    }
    return "";
}

/// @return Whether `text` contains `part`.
bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

/// @return All the notes in one string.
template<typename Real>
std::string notesOf(const RestartData<Real>& restart) {
    std::string all;
    for (const std::string& note : restart.notes) all += note + "\n";
    return all;
}

/// @brief Fails unless two flows hold the same numbers.
template<typename Real>
void expectSameFlow(const HostFlow<Real>& expected, const HostFlow<Real>& actual, const std::string& what) {
    EXPECT_TRUE(expected.temperature.cells == actual.temperature.cells) << what << " temperature";
    for (size_t axis = 0; axis < 3; ++axis) EXPECT_TRUE(expected.velocity[axis].cells == actual.velocity[axis].cells) << what << " velocity " << axis;
}

/// @return The numbers of a field converted to `To`.
template<typename To, typename From>
HostField<To> converted(const HostField<From>& field) {
    HostField<To> result{std::vector<To>(field.cells.size()), field.extents};
    std::transform(field.cells.begin(), field.cells.end(), result.cells.begin(), [](From value) { return (To)value; });
    return result;
}

/// @return The flow converted to `To`.
template<typename To, typename From>
HostFlow<To> convertedFlow(const HostFlow<From>& flow) {
    return {converted<To>(flow.temperature), {converted<To>(flow.velocity[0]), converted<To>(flow.velocity[1]), converted<To>(flow.velocity[2])}};
}

/// @return The directory every file of the calling test goes into.
std::filesystem::path scratch() { return cfd_golden::uniqueRunDirectory("restart_file"); }

/// @brief Replaces a file with its first `count` bytes.
void keepFirstBytes(const std::string& path, size_t count) { std::filesystem::resize_file(path, count); }

/// @return The flow on the file's grid with its walls, the way the interpolation reads it, and the pressure.
std::pair<HostFlow<double>, HostField<double>> flowWithWalls(const CheckpointData<double>& data) {
    const WallBoundaries walls = temperatureWalls();
    return {HostFlow<double>{ghost_layers::temperatureWithWalls(data.current.temperature, walls),
                             {ghost_layers::velocityWithWalls(data.current.velocity[0]), ghost_layers::velocityWithWalls(data.current.velocity[1]),
                              ghost_layers::velocityWithWalls(data.current.velocity[2])}},
            data.pressure};
}

/// @return What the interpolation of GridInterpolation gives for the flow from the file's grid onto the run's, computed here.
std::pair<HostFlow<double>, HostField<double>> interpolatedHere(const std::pair<HostFlow<double>, HostField<double>>& source, const XYZ<int>& fileIntervals,
                                                                const SimulationConfig& run) {
    using grid_interpolation::Quantity;
    SimulationConfig fileConfig = run;
    fileConfig.gridIntervals = fileIntervals;
    const StaggeredGrid fileGrid(fileIntervals), runGrid(run);
    const Mesh<double> fileMesh = Mesh<double>::generate(fileConfig), runMesh = Mesh<double>::generate(run);
    const auto onto = [&](Quantity quantity, const HostField<double>& field) {
        return grid_interpolation::interpolate(quantity, field, fileGrid, fileMesh, runGrid, runMesh);
    };
    return {HostFlow<double>{onto(Quantity::Temperature, source.first.temperature),
                             {onto(Quantity::VelocityX, source.first.velocity[0]), onto(Quantity::VelocityY, source.first.velocity[1]),
                              onto(Quantity::VelocityZ, source.first.velocity[2])}},
            onto(Quantity::Pressure, source.second)};
}

} // namespace

TEST(RestartFileTest, FormatIsFoundFromTheFileAndAWrongNamedFormatIsRefused) {
    const auto directory = scratch();
    const StaggeredGrid grid = gridOf(3, 3, 3);
    const std::string checkpoint = (directory / "checkpoint.cfdc").string();
    const std::string conv = (directory / "Conv.ddd").string();
    CheckpointIO::writeData<double>(checkpoint, grid, patternedData<double>(grid));
    ConvDdd::write<double>(conv, temperatureWalls(), patternedData<double>(grid));

    EXPECT_EQ(RestartFile::formatOf(checkpoint, RestartFormat::DetectFromFile), RestartFormat::Cfdc);
    EXPECT_EQ(RestartFile::formatOf(conv, RestartFormat::DetectFromFile), RestartFormat::AlexConvDdd);
    EXPECT_EQ(RestartFile::formatOf(checkpoint, RestartFormat::Cfdc), RestartFormat::Cfdc);
    EXPECT_EQ(RestartFile::formatOf(conv, RestartFormat::AlexConvDdd), RestartFormat::AlexConvDdd);

    const std::string notCheckpoint = errorMessage([&] { RestartFile::formatOf(conv, RestartFormat::Cfdc); });
    EXPECT_TRUE(contains(notCheckpoint, "restart.restart_file_format")) << notCheckpoint;
    EXPECT_TRUE(contains(notCheckpoint, "original_fortran_conv_ddd")) << notCheckpoint;
    const std::string notConv = errorMessage([&] { RestartFile::formatOf(checkpoint, RestartFormat::AlexConvDdd); });
    EXPECT_TRUE(contains(notConv, "restart.restart_file_format")) << notConv;
    EXPECT_TRUE(contains(notConv, "this_programs_checkpoint")) << notConv;
    EXPECT_TRUE(contains(errorMessage([&] { RestartFile::formatOf((directory / "absent").string(), RestartFormat::DetectFromFile); }), "could not open"));
}

TEST(RestartFileTest, ALoadWithoutAFileIsAProgrammingError) {
    SimulationConfig config = configFor(3, 3, 3, "unused");
    config.restartFile.reset();
    EXPECT_THROW(RestartFile::load<double>(config), std::logic_error);
}

TEST(RestartFileTest, ACheckpointOnTheRunsGridIsReturnedAsWritten) {
    const auto directory = scratch();
    const StaggeredGrid grid = gridOf(4, 3, 5);
    const CheckpointData<double> data = patternedData<double>(grid);
    const std::string path = (directory / "checkpoint.cfdc").string();
    CheckpointIO::writeData<double>(path, grid, data);

    const RestartData<double> restart = RestartFile::load<double>(configFor(4, 3, 5, path));
    expectSameFlow(data.current, restart.current, "current");
    ASSERT_TRUE(restart.old.has_value());
    expectSameFlow(data.old, *restart.old, "old");
    EXPECT_TRUE(restart.pressure.cells == data.pressure.cells);
    EXPECT_EQ(restart.elapsedTime, data.elapsedTime);
    EXPECT_TRUE(contains(notesOf(restart), "a checkpoint written by this program, with double precision numbers")) << notesOf(restart);
    EXPECT_TRUE(contains(notesOf(restart), "The clock starts at 123.456")) << notesOf(restart);
}

TEST(RestartFileTest, ACheckpointOfTheOtherPrecisionIsConvertedAndSaysSo) {
    const auto directory = scratch();
    const StaggeredGrid grid = gridOf(3, 4, 3);
    const CheckpointData<double> doubles = patternedData<double>(grid);
    const CheckpointData<float> singles = patternedData<float>(grid);
    const std::string doublePath = (directory / "double.cfdc").string();
    const std::string singlePath = (directory / "single.cfdc").string();
    CheckpointIO::writeData<double>(doublePath, grid, doubles);
    CheckpointIO::writeData<float>(singlePath, grid, singles);

    const RestartData<float> floatRun = RestartFile::load<float>(configFor(3, 4, 3, doublePath));
    expectSameFlow(convertedFlow<float>(doubles.current), floatRun.current, "double file, float run");
    EXPECT_EQ(floatRun.elapsedTime, (float)doubles.elapsedTime);
    EXPECT_TRUE(contains(notesOf(floatRun), "double precision numbers")) << notesOf(floatRun);

    const RestartData<double> doubleRun = RestartFile::load<double>(configFor(3, 4, 3, singlePath));
    expectSameFlow(convertedFlow<double>(singles.current), doubleRun.current, "float file, double run");
    EXPECT_TRUE(doubleRun.pressure.cells == converted<double>(singles.pressure).cells);
    EXPECT_TRUE(contains(notesOf(doubleRun), "single precision numbers")) << notesOf(doubleRun);
}

TEST(RestartFileTest, AConvDddOnTheRunsGridHasItsWallLayersTakenOffAndKeepsItsOldLevelAndClock) {
    const auto directory = scratch();
    const StaggeredGrid grid = gridOf(4, 3, 5);
    const CheckpointData<double> data = patternedData<double>(grid);
    const std::string path = (directory / "Conv.ddd").string();
    ConvDdd::write<double>(path, temperatureWalls(), data);

    const RestartData<double> restart = RestartFile::load<double>(configFor(4, 3, 5, path));
    expectSameFlow(data.current, restart.current, "current");
    ASSERT_TRUE(restart.old.has_value());
    expectSameFlow(data.old, *restart.old, "old");
    EXPECT_TRUE(restart.pressure.cells == data.pressure.cells);
    EXPECT_EQ(restart.elapsedTime, data.elapsedTime);
    EXPECT_TRUE(contains(notesOf(restart), "the original solver's Conv.ddd, with double precision numbers")) << notesOf(restart);

    const RestartData<float> floatRun = RestartFile::load<float>(configFor(4, 3, 5, path));
    expectSameFlow(convertedFlow<float>(data.current), floatRun.current, "float run");
    EXPECT_EQ(floatRun.elapsedTime, (float)data.elapsedTime);
}

TEST(RestartFileTest, AConvDddOfTheFlowAloneTakesTheOldLevelFromTheCurrentOneAndStartsTheClockAtZero) {
    const auto directory = scratch();
    const StaggeredGrid grid = gridOf(3, 3, 4);
    const CheckpointData<double> data = patternedData<double>(grid);
    const std::string path = (directory / "Conv.ddd").string();
    ConvDdd::write<double>(path, temperatureWalls(), data);

    std::ifstream in(path, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    size_t at = 0;
    for (int record = 0; record < 5; ++record) {
        uint32_t length = 0;
        std::memcpy(&length, bytes.data() + at, sizeof(length));
        at += 8 + (size_t)length;
    }
    keepFirstBytes(path, at);

    const RestartData<double> restart = RestartFile::load<double>(configFor(3, 3, 4, path));
    expectSameFlow(data.current, restart.current, "current");
    EXPECT_FALSE(restart.old.has_value());
    EXPECT_EQ(restart.elapsedTime, 0.0);
    EXPECT_TRUE(contains(notesOf(restart), "holds no old time level")) << notesOf(restart);
    EXPECT_TRUE(contains(notesOf(restart), "holds no clock")) << notesOf(restart);
}

TEST(RestartFileTest, TheClockStartsAtZeroWhenAskedForWhicheverFormatTheFileHas) {
    const auto directory = scratch();
    const StaggeredGrid grid = gridOf(3, 4, 3);
    const CheckpointData<double> data = patternedData<double>(grid);
    const std::string checkpoint = (directory / "checkpoint.cfdc").string();
    const std::string conv = (directory / "Conv.ddd").string();
    CheckpointIO::writeData<double>(checkpoint, grid, data);
    ConvDdd::write<double>(conv, temperatureWalls(), data);
    for (const std::string& path : {checkpoint, conv}) {
        SimulationConfig config = configFor(3, 4, 3, path);
        EXPECT_EQ(RestartFile::load<double>(config).elapsedTime, data.elapsedTime) << path;
        config.restartResetClock = true;
        const RestartData<double> restart = RestartFile::load<double>(config);
        EXPECT_EQ(restart.elapsedTime, 0.0) << path;
        EXPECT_TRUE(contains(notesOf(restart), "restart.reset_clock_to_zero_after_reading")) << notesOf(restart);
        expectSameFlow(data.current, restart.current, "resetting the clock must not change the flow");
        ASSERT_TRUE(restart.old.has_value());
    }
}

TEST(RestartFileTest, AFileForAnotherGridIsRefusedWithAMessageThatNamesBothGridsAndTheSetting) {
    const auto directory = scratch();
    const StaggeredGrid grid = gridOf(4, 3, 5);
    const std::string checkpoint = (directory / "checkpoint.cfdc").string();
    const std::string conv = (directory / "Conv.ddd").string();
    CheckpointIO::writeData<double>(checkpoint, grid, patternedData<double>(grid));
    ConvDdd::write<double>(conv, temperatureWalls(), patternedData<double>(grid));
    for (const std::string& path : {checkpoint, conv}) {
        const std::string message = errorMessage([&] { RestartFile::load<double>(configFor(5, 3, 5, path)); });
        EXPECT_TRUE(contains(message, "4x3x5")) << message;
        EXPECT_TRUE(contains(message, "5x3x5")) << message;
        EXPECT_TRUE(contains(message, "restart.interpolate_restart_file_onto_this_runs_grid_if_its_grid_differs")) << message;
        EXPECT_TRUE(contains(message, "grid.number_of_grid_intervals_along_")) << message;
    }
}

TEST(RestartFileTest, AFileForAnotherGridIsInterpolatedOntoTheRunsGridWhenTheConfigurationAllowsIt) {
    const auto directory = scratch();
    const StaggeredGrid fileGrid = gridOf(5, 4, 3);
    const CheckpointData<double> data = patternedData<double>(fileGrid);
    const std::string checkpoint = (directory / "checkpoint.cfdc").string();
    const std::string conv = (directory / "Conv.ddd").string();
    CheckpointIO::writeData<double>(checkpoint, fileGrid, data);
    ConvDdd::write<double>(conv, temperatureWalls(), data);

    for (const std::string& path : {checkpoint, conv}) {
        SCOPED_TRACE(path);
        SimulationConfig config = configFor(7, 3, 4, path);
        config.interpolateRestartOntoThisGrid = true;
        const auto expected = interpolatedHere(flowWithWalls(data), fileGrid.intervals, config);

        const RestartData<double> restart = RestartFile::load<double>(config);
        expectSameFlow(expected.first, restart.current, "current");
        EXPECT_TRUE(restart.pressure.cells == expected.second.cells);
        EXPECT_FALSE(restart.old.has_value()) << "as Mesh_Intrp leaves it, the old level is the current one";
        EXPECT_EQ(restart.elapsedTime, 0.0) << "the file's clock is " << data.elapsedTime << " and the interpolated start has none";
        const std::string notes = notesOf(restart);
        EXPECT_TRUE(contains(notes, "interpolated onto this run's grid")) << notes;
        EXPECT_TRUE(contains(notes, "5x4x3")) << notes;
        EXPECT_TRUE(contains(notes, "7x3x4")) << notes;
        EXPECT_TRUE(contains(notes, "the clock starts at 0")) << notes;

        const RestartData<float> floatRun = RestartFile::load<float>(config);
        expectSameFlow(convertedFlow<float>(expected.first), floatRun.current, "float run");
        EXPECT_EQ(floatRun.elapsedTime, 0.0f);
    }
}

TEST(RestartFileTest, TheInterpolationSwitchChangesNothingWhenTheFilesGridIsTheRuns) {
    const auto directory = scratch();
    const StaggeredGrid grid = gridOf(4, 4, 3);
    const CheckpointData<double> data = patternedData<double>(grid);
    const std::string checkpoint = (directory / "checkpoint.cfdc").string();
    const std::string conv = (directory / "Conv.ddd").string();
    CheckpointIO::writeData<double>(checkpoint, grid, data);
    ConvDdd::write<double>(conv, temperatureWalls(), data);
    for (const std::string& path : {checkpoint, conv}) {
        SimulationConfig config = configFor(4, 4, 3, path);
        config.interpolateRestartOntoThisGrid = true;
        const RestartData<double> restart = RestartFile::load<double>(config);
        expectSameFlow(data.current, restart.current, "current");
        ASSERT_TRUE(restart.old.has_value()) << path;
        expectSameFlow(data.old, *restart.old, "old");
        EXPECT_EQ(restart.elapsedTime, data.elapsedTime) << path;
        EXPECT_FALSE(contains(notesOf(restart), "interpolated")) << notesOf(restart);
    }
}

TEST(RestartFileTest, ASinglePrecisionCheckpointOfAnotherGridIsInterpolatedFromItsValues) {
    const auto directory = scratch();
    const StaggeredGrid fileGrid = gridOf(4, 5, 3);
    const CheckpointData<float> singles = patternedData<float>(fileGrid);
    const std::string path = (directory / "single.cfdc").string();
    CheckpointIO::writeData<float>(path, fileGrid, singles);
    SimulationConfig config = configFor(3, 4, 5, path);
    config.interpolateRestartOntoThisGrid = true;
    const auto expected = interpolatedHere(flowWithWalls(singles.convertedTo<double>()), fileGrid.intervals, config);
    const RestartData<double> restart = RestartFile::load<double>(config);
    expectSameFlow(expected.first, restart.current, "current");
    EXPECT_TRUE(restart.pressure.cells == expected.second.cells);
    EXPECT_TRUE(contains(notesOf(restart), "single precision numbers")) << notesOf(restart);
}

TEST(RestartFileTest, DamagedFilesAreReportedByTheReaderOfTheirKind) {
    const auto directory = scratch();
    const StaggeredGrid grid = gridOf(3, 3, 3);
    const std::string checkpoint = (directory / "checkpoint.cfdc").string();
    const std::string conv = (directory / "Conv.ddd").string();
    CheckpointIO::writeData<double>(checkpoint, grid, patternedData<double>(grid));
    ConvDdd::write<double>(conv, temperatureWalls(), patternedData<double>(grid));
    keepFirstBytes(checkpoint, std::filesystem::file_size(checkpoint) - 8);
    keepFirstBytes(conv, std::filesystem::file_size(conv) / 2);
    EXPECT_TRUE(contains(errorMessage([&] { RestartFile::load<double>(configFor(3, 3, 3, checkpoint)); }), "file truncated or corrupt"));
    EXPECT_TRUE(contains(errorMessage([&] { RestartFile::load<double>(configFor(3, 3, 3, conv)); }), "ends in the middle of record"));

    const std::string empty = (directory / "empty").string();
    { std::ofstream out(empty, std::ios::binary); }
    EXPECT_TRUE(contains(errorMessage([&] { RestartFile::load<double>(configFor(3, 3, 3, empty)); }), "is empty"));
    EXPECT_TRUE(contains(errorMessage([&] { RestartFile::load<double>(configFor(3, 3, 3, (directory / "absent").string())); }), "could not open"));
}
