/**
 * @file test_checkpoint_io.cpp
 * @brief GoogleTest verification of CheckpointIO's file format and its error handling, through
 * writeData() and readData().
 *
 * CheckpointIO::write() and read() only move the fields between the GPUs and the host around
 * these two, so testing them covers the bytes production writes and reads. The layout test
 * names the arrays one by one rather than going through CheckpointData::forEachArray, because a
 * round trip alone cannot notice the file's order changing.
 */
#include <gtest/gtest.h>
#include "setup/CheckpointIO.h"
#include "CfdTestHelpers.h"
#include "GoldenSupport.h"
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace {

/// @return The grid of nx by ny by nz intervals.
StaggeredGrid gridOf(int nx, int ny, int nz) {
    SimulationConfig config;
    config.gridIntervals = XYZ<int>(nx, ny, nz);
    return StaggeredGrid(config);
}

/// @return Each array of `data` with its label, in the order the file holds them.
template<typename Real>
std::vector<std::pair<std::string, const HostField<Real>*>> labelledArrays(const CheckpointData<Real>& data) {
    std::vector<std::pair<std::string, const HostField<Real>*>> arrays;
    data.forEachArray([&](const char* label, const HostField<Real>& array) { arrays.emplace_back(label, &array); });
    return arrays;
}

/**
 * @return Data whose every value tells which array and which position it belongs to, so a
 * swapped array, a wrong offset or a truncated read cannot pass by coincidence.
 */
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

/// @brief Fails unless every array and the time are equal, bit for bit.
template<typename Real>
void expectEqual(const CheckpointData<Real>& expected, const CheckpointData<Real>& actual) {
    const auto expectedArrays = labelledArrays(expected);
    const auto actualArrays = labelledArrays(actual);
    ASSERT_EQ(expectedArrays.size(), actualArrays.size());
    for (size_t array = 0; array < expectedArrays.size(); ++array)
        EXPECT_TRUE(expectedArrays[array].second->cells == actualArrays[array].second->cells) << expectedArrays[array].first;
    EXPECT_EQ(expected.elapsedTime, actual.elapsedTime);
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

/// @return The path of a new checkpoint holding patterned data for `grid`.
std::string writePatterned(const std::filesystem::path& directory, const char* name, const StaggeredGrid& grid) {
    const std::string path = (directory / name).string();
    CheckpointIO::writeData<double>(path, grid, patternedData<double>(grid));
    return path;
}

} // namespace

TEST(CheckpointIOTest, RoundTripAcrossGridSizes) {
    const auto directory = cfd_golden::uniqueRunDirectory("checkpoint_io");
    int caseIndex = 0;
    for (int nx : {3, 5})
        for (int ny : {4, 6})
            for (int nz : {2, 7}) {
                const StaggeredGrid grid = gridOf(nx, ny, nz);
                const std::string path = writePatterned(directory, ("case_" + std::to_string(caseIndex++) + ".bin").c_str(), grid);
                expectEqual(patternedData<double>(grid), CheckpointIO::readData<double>(path, grid));
            }
}

TEST(CheckpointIOTest, RoundTripInSinglePrecision) {
    const auto directory = cfd_golden::uniqueRunDirectory("checkpoint_io");
    const StaggeredGrid grid = gridOf(4, 3, 5);
    const std::string path = (directory / "single.bin").string();
    CheckpointIO::writeData<float>(path, grid, patternedData<float>(grid));
    expectEqual(patternedData<float>(grid), CheckpointIO::readData<float>(path, grid));
    const size_t cellCentred = 5 * 4 * 6, vx = 4 * 4 * 6, vy = 5 * 3 * 6, vz = 5 * 4 * 5;
    const size_t valueCount = 3 * cellCentred + 2 * (vx + vy + vz) + 1;
    EXPECT_EQ(std::filesystem::file_size(path), sizeof(CheckpointHeader) + valueCount * sizeof(float));
}

TEST(CheckpointIOTest, FileHoldsTheHeaderTheArraysInTheDocumentedOrderAndTheTime) {
    const int nx = 3, ny = 4, nz = 2;
    const StaggeredGrid grid = gridOf(nx, ny, nz);
    const CheckpointData<double> data = patternedData<double>(grid);
    const std::string path = (cfd_golden::uniqueRunDirectory("checkpoint_io") / "layout.bin").string();
    CheckpointIO::writeData<double>(path, grid, data);

    const std::vector<std::pair<const HostField<double>*, size_t>> expectedArrays = {
        {&data.current.temperature, (size_t)(nx + 1) * (ny + 1) * (nz + 1)}, {&data.current.velocity[0], (size_t)nx * (ny + 1) * (nz + 1)},
        {&data.current.velocity[1], (size_t)(nx + 1) * ny * (nz + 1)},       {&data.current.velocity[2], (size_t)(nx + 1) * (ny + 1) * nz},
        {&data.pressure, (size_t)(nx + 1) * (ny + 1) * (nz + 1)},            {&data.old.temperature, (size_t)(nx + 1) * (ny + 1) * (nz + 1)},
        {&data.old.velocity[0], (size_t)nx * (ny + 1) * (nz + 1)},           {&data.old.velocity[1], (size_t)(nx + 1) * ny * (nz + 1)},
        {&data.old.velocity[2], (size_t)(nx + 1) * (ny + 1) * nz}};
    std::ifstream in(path, std::ios::binary);
    CheckpointHeader header{0, XYZ<int32_t>(0, 0, 0)};
    in.read(reinterpret_cast<char*>(&header), sizeof(header));
    EXPECT_EQ(header.magic, 0x43464443u);
    EXPECT_EQ(header.intervals.x, nx);
    EXPECT_EQ(header.intervals.y, ny);
    EXPECT_EQ(header.intervals.z, nz);
    for (const auto& [array, count] : expectedArrays) {
        std::vector<double> stored(count);
        in.read(reinterpret_cast<char*>(stored.data()), (std::streamsize)(count * sizeof(double)));
        EXPECT_TRUE(stored == array->cells);
    }
    double elapsedTime = 0.0;
    in.read(reinterpret_cast<char*>(&elapsedTime), sizeof(elapsedTime));
    EXPECT_EQ(elapsedTime, data.elapsedTime);
    in.peek();
    EXPECT_TRUE(in.eof());
}

TEST(CheckpointIOTest, ReadThrowsWhenGridExtentsDoNotMatch) {
    const auto directory = cfd_golden::uniqueRunDirectory("checkpoint_io");
    const std::string path = writePatterned(directory, "mismatched_extents.bin", gridOf(4, 5, 3));
    const std::string message = errorMessage([&] { CheckpointIO::readData<double>(path, gridOf(5, 5, 3)); });
    EXPECT_TRUE(contains(message, "4x5x3")) << message;
    EXPECT_TRUE(contains(message, "5x5x3")) << message;
}

TEST(CheckpointIOTest, ReadThrowsWhenHeaderMagicIsInvalid) {
    const auto directory = cfd_golden::uniqueRunDirectory("checkpoint_io");
    const std::string path = (directory / "bad_magic.bin").string();
    {
        std::ofstream out(path, std::ios::binary);
        const CheckpointHeader badHeader{0xDEADBEEFu, XYZ<int32_t>(4, 5, 3)};
        out.write(reinterpret_cast<const char*>(&badHeader), sizeof(badHeader));
    }
    EXPECT_TRUE(contains(errorMessage([&] { CheckpointIO::readData<double>(path, gridOf(4, 5, 3)); }), "not a valid checkpoint"));
}

TEST(CheckpointIOTest, ReadNamesTheArrayWhereTheFileEnds) {
    const auto directory = cfd_golden::uniqueRunDirectory("checkpoint_io");
    const StaggeredGrid grid = gridOf(4, 5, 3);
    const std::string path = writePatterned(directory, "truncated.bin", grid);
    const size_t temperatureBytes = (size_t)5 * 6 * 4 * sizeof(double);
    std::filesystem::resize_file(path, sizeof(CheckpointHeader) + temperatureBytes + 10);
    EXPECT_TRUE(contains(errorMessage([&] { CheckpointIO::readData<double>(path, grid); }), "'Vx (current)'"));
}

TEST(CheckpointIOTest, ReadNamesTheElapsedTimeWhenOnlyItIsMissing) {
    const auto directory = cfd_golden::uniqueRunDirectory("checkpoint_io");
    const StaggeredGrid grid = gridOf(4, 5, 3);
    const std::string path = writePatterned(directory, "no_time.bin", grid);
    std::filesystem::resize_file(path, std::filesystem::file_size(path) - 1);
    EXPECT_TRUE(contains(errorMessage([&] { CheckpointIO::readData<double>(path, grid); }), "'elapsed time'"));
}

TEST(CheckpointIOTest, ReadThrowsWhenFileDoesNotExist) {
    const auto directory = cfd_golden::uniqueRunDirectory("checkpoint_io");
    const std::string path = (directory / "does_not_exist.bin").string();
    EXPECT_TRUE(contains(errorMessage([&] { CheckpointIO::readData<double>(path, gridOf(4, 5, 3)); }), "could not open"));
}

TEST(CheckpointIOTest, WriteThrowsWhenDirectoryDoesNotExist) {
    const auto directory = cfd_golden::uniqueRunDirectory("checkpoint_io");
    const StaggeredGrid grid = gridOf(2, 2, 2);
    const std::string path = (directory / "missing_subdirectory" / "checkpoint.bin").string();
    EXPECT_THROW(CheckpointIO::writeData<double>(path, grid, patternedData<double>(grid)), std::runtime_error);
}
