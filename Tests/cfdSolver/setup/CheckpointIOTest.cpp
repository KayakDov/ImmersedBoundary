/**
 * @file CheckpointIOTest.cpp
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
#include "common/TextChecks.h"
#include "common/ThrownErrors.h"
#include "setup/CheckpointTestData.h"
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace {

using checkpoint_test::gridOf;
using checkpoint_test::expectEqual;
using checkpoint_test::patternedData;
using test_errors::runtimeErrorOf;
using test_text::contains;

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
    const std::string message = runtimeErrorOf([&] { CheckpointIO::readData<double>(path, gridOf(5, 5, 3)); });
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
    EXPECT_TRUE(contains(runtimeErrorOf([&] { CheckpointIO::readData<double>(path, gridOf(4, 5, 3)); }), "not a valid checkpoint"));
}

TEST(CheckpointIOTest, ReadNamesTheArrayWhereTheFileEnds) {
    const auto directory = cfd_golden::uniqueRunDirectory("checkpoint_io");
    const StaggeredGrid grid = gridOf(4, 5, 3);
    const std::string path = writePatterned(directory, "truncated.bin", grid);
    const size_t temperatureBytes = (size_t)5 * 6 * 4 * sizeof(double);
    std::filesystem::resize_file(path, sizeof(CheckpointHeader) + temperatureBytes + 10);
    EXPECT_TRUE(contains(runtimeErrorOf([&] { CheckpointIO::readData<double>(path, grid); }), "'Vx (current)'"));
}

TEST(CheckpointIOTest, ReadNamesTheElapsedTimeWhenOnlyItIsMissing) {
    const auto directory = cfd_golden::uniqueRunDirectory("checkpoint_io");
    const StaggeredGrid grid = gridOf(4, 5, 3);
    const std::string path = writePatterned(directory, "no_time.bin", grid);
    std::filesystem::resize_file(path, std::filesystem::file_size(path) - 1);
    EXPECT_TRUE(contains(runtimeErrorOf([&] { CheckpointIO::readData<double>(path, grid); }), "'elapsed time'"));
}

TEST(CheckpointIOTest, ReadThrowsWhenFileDoesNotExist) {
    const auto directory = cfd_golden::uniqueRunDirectory("checkpoint_io");
    const std::string path = (directory / "does_not_exist.bin").string();
    EXPECT_TRUE(contains(runtimeErrorOf([&] { CheckpointIO::readData<double>(path, gridOf(4, 5, 3)); }), "could not open"));
}

TEST(CheckpointIOTest, WriteThrowsWhenDirectoryDoesNotExist) {
    const auto directory = cfd_golden::uniqueRunDirectory("checkpoint_io");
    const StaggeredGrid grid = gridOf(2, 2, 2);
    const std::string path = (directory / "missing_subdirectory" / "checkpoint.bin").string();
    EXPECT_THROW(CheckpointIO::writeData<double>(path, grid, patternedData<double>(grid)), std::runtime_error);
}
