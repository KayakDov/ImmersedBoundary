/**
 * @file test_conv_ddd.cpp
 * @brief GoogleTest verification of ConvDdd, which reads and writes the original solver's restart file Conv.ddd.
 *
 * A round trip alone cannot show that the file is the original's, because a mistake that writing
 * and reading share, such as a wrong wall layer, passes it. The layout tests therefore parse the
 * bytes of the file themselves, and work out every wall layer from the rule that GhostLayers.h
 * states, with code of their own that does not call the code under test. The error tests build
 * damaged files byte by byte and check that each is refused with a message that says what is
 * wrong with it.
 */
#include <gtest/gtest.h>
#include "setup/ConvDdd.h"
#include "GoldenSupport.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

/// @return The grid of nx by ny by nz intervals.
StaggeredGrid gridOf(int nx, int ny, int nz) { return StaggeredGrid(XYZ<int>(nx, ny, nz)); }

/// @return The cells of an array with these extents.
size_t cellsOf(const XYZ<int>& extents) { return (size_t)extents.x * (size_t)extents.y * (size_t)extents.z; }

/// @return How many elements the Fortran dimension lo:hi has.
uint64_t fortranExtent(int lo, int hi) { return (uint64_t)(hi - lo + 1); }

/**
 * @return The lengths in bytes of the first five records on a grid of nx by ny by nz intervals, worked out from the
 * declarations in the original's Outp: VMx(0:Nx1,0:Ny2,0:Nz2), VMy(0:Nx2,0:Ny1,0:Nz2), VMz(0:Nx2,0:Ny2,0:Nz1),
 * Tmpr(0:Nx2,0:Ny2,0:Nz2) and Prs(1:Nx1,1:Ny1,1:Nz1), all of 8-byte numbers.
 */
std::array<uint64_t, 5> originalsRecordBytes(int nx, int ny, int nz) {
    const int nx1 = nx + 1, nx2 = nx + 2, ny1 = ny + 1, ny2 = ny + 2, nz1 = nz + 1, nz2 = nz + 2;
    return {fortranExtent(0, nx1) * fortranExtent(0, ny2) * fortranExtent(0, nz2) * 8, fortranExtent(0, nx2) * fortranExtent(0, ny1) * fortranExtent(0, nz2) * 8,
            fortranExtent(0, nx2) * fortranExtent(0, ny2) * fortranExtent(0, nz1) * 8, fortranExtent(0, nx2) * fortranExtent(0, ny2) * fortranExtent(0, nz2) * 8,
            fortranExtent(1, nx1) * fortranExtent(1, ny1) * fortranExtent(1, nz1) * 8};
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

/// @return The field's numbers as double.
template<typename Real>
std::vector<double> asDouble(const HostField<Real>& field) {
    return std::vector<double>(field.cells.begin(), field.cells.end());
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

/// @brief One record of a Fortran unformatted file, as the bytes hold it.
struct RawRecord {
    uint32_t openingMarker = 0;
    uint32_t closingMarker = 0;
    std::vector<double> numbers;
};

/// @return The records of the file at `path`, parsed here and not by ConvDdd.
std::vector<RawRecord> parseRecords(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::vector<RawRecord> records;
    uint32_t opening = 0;
    while (in.read(reinterpret_cast<char*>(&opening), sizeof(opening))) {
        RawRecord record;
        record.openingMarker = opening;
        record.numbers.resize(opening / sizeof(double));
        in.read(reinterpret_cast<char*>(record.numbers.data()), (std::streamsize)opening);
        in.read(reinterpret_cast<char*>(&record.closingMarker), sizeof(record.closingMarker));
        records.push_back(std::move(record));
    }
    return records;
}

/// @return All the bytes of a file.
std::vector<char> bytesOf(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

/// @brief Replaces the file at `path` with these bytes.
void writeBytes(const std::string& path, const std::vector<char>& bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(bytes.data(), (std::streamsize)bytes.size());
}

/// @return A Fortran record holding `payload`: the length, the bytes, the length again, with the markers' bytes in the opposite order if `swapMarkers`.
std::vector<char> fortranRecord(const std::vector<char>& payload, bool swapMarkers = false, int32_t closingDifference = 0) {
    const auto marker = [&](uint32_t length) {
        if (swapMarkers) length = (length >> 24) | ((length >> 8) & 0xFF00u) | ((length << 8) & 0xFF0000u) | (length << 24);
        std::vector<char> bytes(sizeof(length));
        std::memcpy(bytes.data(), &length, sizeof(length));
        return bytes;
    };
    std::vector<char> record = marker((uint32_t)payload.size());
    record.insert(record.end(), payload.begin(), payload.end());
    const std::vector<char> closing = marker((uint32_t)((int64_t)payload.size() + closingDifference));
    record.insert(record.end(), closing.begin(), closing.end());
    return record;
}

/// @return `count` numbers' bytes, each equal to `value`.
std::vector<char> numbersOf(size_t count, double value) {
    std::vector<char> bytes(count * sizeof(double));
    for (size_t i = 0; i < count; ++i) std::memcpy(bytes.data() + i * sizeof(double), &value, sizeof(double));
    return bytes;
}

/// @return The bytes of the first `count` records of the file's `bytes`, which are as long as the records say.
std::vector<char> firstRecordsOf(const std::vector<char>& bytes, size_t count) {
    size_t at = 0;
    for (size_t record = 0; record < count; ++record) {
        uint32_t length = 0;
        std::memcpy(&length, bytes.data() + at, sizeof(length));
        at += 8 + (size_t)length;
    }
    return std::vector<char>(bytes.begin(), bytes.begin() + (std::ptrdiff_t)at);
}

/**
 * @brief The wall rule, worked out afresh: what the original's array holds at a position of its own indexing.
 * @param inside A field's cells inside the walls.
 * @param i Index along x in the original's array, which starts with the wall at 0.
 * @param j Index along y.
 * @param k Index along z.
 * @param temperatureBoundaries The kind of wall on each axis if the field is the temperature, or null for a velocity component, whose wall layers hold zero.
 * @return The value: zero past a Dirichlet wall on any axis, and otherwise the value of the cell that the position is clamped to.
 */
double paddedValue(const HostField<double>& inside, int i, int j, int k, const WallBoundaries* temperatureBoundaries) {
    const int position[3] = {i - 1, j - 1, k - 1};
    const int count[3] = {inside.extents.x, inside.extents.y, inside.extents.z};
    int clamped[3];
    for (int axis = 0; axis < 3; ++axis) {
        clamped[axis] = std::min(std::max(position[axis], 0), count[axis] - 1);
        const bool pastWall = clamped[axis] != position[axis];
        const bool pastHighWall = position[axis] > clamped[axis];
        if (pastWall && (!temperatureBoundaries || temperatureBoundaries->of((size_t)axis, pastHighWall) == BoundaryKind::Dirichlet)) return 0.0;
    }
    return inside.cells[(size_t)clamped[0] + (size_t)count[0] * ((size_t)clamped[1] + (size_t)count[1] * (size_t)clamped[2])];
}

/// @return The original's array for a field: `inside` with a wall layer on every side, x varying fastest.
std::vector<double> paddedArray(const HostField<double>& inside, const WallBoundaries* temperatureBoundaries) {
    std::vector<double> padded;
    for (int k = 0; k < inside.extents.z + 2; ++k)
        for (int j = 0; j < inside.extents.y + 2; ++j)
            for (int i = 0; i < inside.extents.x + 2; ++i) padded.push_back(paddedValue(inside, i, j, k, temperatureBoundaries));
    return padded;
}

/// @return Every combination of a Dirichlet or Neumann kind on each of the six walls.
std::vector<WallBoundaries> allBoundaryCombinations() {
    std::vector<WallBoundaries> combinations;
    for (int bits = 0; bits < 64; ++bits) {
        const auto kind = [bits](int wall) { return (bits >> wall) & 1 ? BoundaryKind::Neumann : BoundaryKind::Dirichlet; };
        combinations.emplace_back(XYZ<BoundaryKind>(kind(0), kind(1), kind(2)), XYZ<BoundaryKind>(kind(3), kind(4), kind(5)));
    }
    return combinations;
}

/// @return A name for a boundary combination, for the failure messages.
std::string nameOf(const WallBoundaries& boundaries) {
    std::string name;
    for (size_t axis = 0; axis < 3; ++axis) name += boundaries.low[axis] == BoundaryKind::Dirichlet ? 'D' : 'N';
    name += '/';
    for (size_t axis = 0; axis < 3; ++axis) name += boundaries.high[axis] == BoundaryKind::Dirichlet ? 'D' : 'N';
    return name;
}

/// @return The directory every file of the calling test goes into.
std::filesystem::path scratch() { return cfd_golden::uniqueRunDirectory("conv_ddd"); }

/// @return The path of a Conv.ddd that `data` was written to, with the given temperature walls.
template<typename Real>
std::string writeConvDdd(const std::filesystem::path& directory, const char* name, const WallBoundaries& boundaries, const CheckpointData<Real>& data) {
    const std::string path = (directory / name).string();
    ConvDdd::write<Real>(path, boundaries, data);
    return path;
}

} // namespace

TEST(ConvDddTest, WritesTheOriginalsTenRecordsInOrderWithTheOriginalsWallLayers) {
    const auto directory = scratch();
    const StaggeredGrid grid = gridOf(3, 2, 4);
    const CheckpointData<double> data = patternedData<double>(grid);
    for (const WallBoundaries& boundaries : allBoundaryCombinations()) {
        SCOPED_TRACE("temperature walls " + nameOf(boundaries));
        const std::string path = writeConvDdd(directory, "layout.ddd", boundaries, data);
        const std::vector<RawRecord> records = parseRecords(path);
        ASSERT_EQ(records.size(), 10u);

        const std::array<std::vector<double>, 9> expected = {
            paddedArray(data.current.velocity[0], nullptr), paddedArray(data.current.velocity[1], nullptr),
            paddedArray(data.current.velocity[2], nullptr), paddedArray(data.current.temperature, &boundaries),
            data.pressure.cells,
            paddedArray(data.old.velocity[0], nullptr),     paddedArray(data.old.velocity[1], nullptr),
            paddedArray(data.old.velocity[2], nullptr),     paddedArray(data.old.temperature, &boundaries)};
        const std::array<const char*, 9> names = {"Vx", "Vy", "Vz", "T", "P", "VxOld", "VyOld", "VzOld", "TOld"};
        for (size_t record = 0; record < 9; ++record) {
            EXPECT_EQ(records[record].openingMarker, expected[record].size() * sizeof(double)) << names[record];
            EXPECT_EQ(records[record].closingMarker, records[record].openingMarker) << names[record];
            EXPECT_TRUE(records[record].numbers == expected[record]) << names[record];
        }
        EXPECT_EQ(records[9].openingMarker, sizeof(double));
        EXPECT_EQ(records[9].closingMarker, sizeof(double));
        ASSERT_EQ(records[9].numbers.size(), 1u);
        EXPECT_EQ(records[9].numbers[0], data.elapsedTime);
    }
}

TEST(ConvDddTest, RecordSizesAreTheOriginalsArrayDimensions) {
    const int nx = 5, ny = 3, nz = 4;
    const std::string path = writeConvDdd(scratch(), "sizes.ddd", WallBoundaries::fill(BoundaryKind::Neumann), patternedData<double>(gridOf(nx, ny, nz)));
    const std::vector<RawRecord> records = parseRecords(path);
    ASSERT_EQ(records.size(), 10u);
    const std::array<uint64_t, 5> bytes = originalsRecordBytes(nx, ny, nz);
    const std::array<const char*, 5> names = {"VMx(0:Nx1, 0:Ny2, 0:Nz2)", "VMy(0:Nx2, 0:Ny1, 0:Nz2)", "VMz(0:Nx2, 0:Ny2, 0:Nz1)", "Tmpr(0:Nx2, 0:Ny2, 0:Nz2)",
                                              "Prs(1:Nx1, 1:Ny1, 1:Nz1)"};
    for (size_t record = 0; record < 5; ++record) {
        EXPECT_EQ(records[record].openingMarker, bytes[record]) << names[record];
        EXPECT_EQ(records[record].numbers.size() * sizeof(double), bytes[record]) << names[record];
    }
    for (size_t record = 0; record < 4; ++record) EXPECT_EQ(records[5 + record].numbers.size(), records[record].numbers.size()) << "old level, record " << 6 + record;
}

/**
 * The largest array is the temperature's, 8 (Nx+3)(Ny+3)(Nz+3) bytes, because it has wall layers on every side while each velocity
 * lacks one along its own axis and the pressure has none. The size is checked against the original's declarations on grids that differ
 * along every axis, and at the edge of what one record can hold, which lies between 642 and 643 intervals along every axis.
 */
TEST(ConvDddTest, TheLargestRecordIsTheTemperaturesAndTheLimitFallsBetween642And643IntervalsAlongEveryAxis) {
    for (const XYZ<int>& intervals : {XYZ<int>(5, 3, 4), XYZ<int>(2, 9, 6), XYZ<int>(100, 100, 100), XYZ<int>(7, 7, 7), XYZ<int>(300, 20, 40)}) {
        const std::array<uint64_t, 5> bytes = originalsRecordBytes(intervals.x, intervals.y, intervals.z);
        EXPECT_EQ(ConvDdd::largestRecordBytes(intervals), *std::max_element(bytes.begin(), bytes.end())) << intervals.x << " x " << intervals.y << " x " << intervals.z;
        EXPECT_EQ(ConvDdd::largestRecordBytes(intervals), bytes[3]) << "the temperature's record: " << intervals.x << " x " << intervals.y << " x " << intervals.z;
    }
    EXPECT_EQ(ConvDdd::largestRecordBytes(XYZ<int>(642, 642, 642)), 2146689000ull);
    EXPECT_LE(ConvDdd::largestRecordBytes(XYZ<int>(642, 642, 642)), ConvDdd::kLargestRecordBytes);
    EXPECT_EQ(ConvDdd::largestRecordBytes(XYZ<int>(643, 643, 643)), 2156689088ull);
    EXPECT_GT(ConvDdd::largestRecordBytes(XYZ<int>(643, 643, 643)), ConvDdd::kLargestRecordBytes);
    EXPECT_LT(ConvDdd::largestRecordBytes(XYZ<int>(643, 643, 100)), ConvDdd::kLargestRecordBytes) << "the limit is on the product, so a grid that is long along two axes only fits";
}

TEST(ConvDddTest, ReadsBackWhatWasWrittenInDoubleAndInSinglePrecisionAcrossGridsAndWalls) {
    const auto directory = scratch();
    for (const StaggeredGrid& grid : {gridOf(1, 1, 1), gridOf(2, 3, 4), gridOf(5, 2, 3), gridOf(4, 4, 4), gridOf(7, 1, 2)}) {
        for (const WallBoundaries& boundaries : allBoundaryCombinations()) {
            SCOPED_TRACE("grid " + std::to_string(grid.intervals.x) + "x" + std::to_string(grid.intervals.y) + "x" + std::to_string(grid.intervals.z) +
                         ", temperature walls " + nameOf(boundaries));
            const CheckpointData<double> data = patternedData<double>(grid);
            const ConvDdd::Contents file = ConvDdd::read(writeConvDdd(directory, "round_trip.ddd", boundaries, data));
            EXPECT_EQ(file.intervals.x, grid.intervals.x);
            EXPECT_EQ(file.intervals.y, grid.intervals.y);
            EXPECT_EQ(file.intervals.z, grid.intervals.z);
            EXPECT_TRUE(file.hasClock);
            EXPECT_EQ(file.clock, data.elapsedTime);
            ASSERT_TRUE(file.old.has_value());
            EXPECT_TRUE(file.pressure.cells == data.pressure.cells);
            EXPECT_TRUE(file.current.temperature.cells == paddedArray(data.current.temperature, &boundaries));
            EXPECT_TRUE(file.old->temperature.cells == paddedArray(data.old.temperature, &boundaries));
            for (size_t axis = 0; axis < 3; ++axis) {
                EXPECT_TRUE(file.current.velocity[axis].cells == paddedArray(data.current.velocity[axis], nullptr)) << "current axis " << axis;
                EXPECT_TRUE(file.old->velocity[axis].cells == paddedArray(data.old.velocity[axis], nullptr)) << "old axis " << axis;
            }

            const CheckpointData<float> single = patternedData<float>(grid);
            const ConvDdd::Contents fromSingle = ConvDdd::read(writeConvDdd(directory, "round_trip_single.ddd", boundaries, single));
            EXPECT_TRUE(fromSingle.pressure.cells == asDouble(single.pressure));
            EXPECT_EQ(fromSingle.clock, (double)single.elapsedTime);
            EXPECT_TRUE(fromSingle.current.temperature.cells == paddedArray(HostField<double>{asDouble(single.current.temperature), single.current.temperature.extents}, &boundaries));
        }
    }
}

TEST(ConvDddTest, TheGridIsFoundFromTheRecordSizesOfEveryGridUpToTwelveIntervalsPerAxis) {
    for (int nx = 1; nx <= 12; ++nx)
        for (int ny = 1; ny <= 12; ++ny)
            for (int nz = 1; nz <= 12; ++nz) {
                const std::optional<XYZ<int>> found = ConvDdd::gridOfRecordSizes(originalsRecordBytes(nx, ny, nz));
                ASSERT_TRUE(found.has_value()) << nx << "x" << ny << "x" << nz;
                ASSERT_TRUE(found->x == nx && found->y == ny && found->z == nz)
                    << nx << "x" << ny << "x" << nz << " was read as " << found->x << "x" << found->y << "x" << found->z;
            }
}

TEST(ConvDddTest, RecordSizesThatFitNoGridGiveNoGrid) {
    const std::array<uint64_t, 5> sizes = originalsRecordBytes(4, 5, 6);
    ASSERT_TRUE(ConvDdd::gridOfRecordSizes(sizes).has_value());

    for (size_t record = 0; record < 5; ++record) {
        std::array<uint64_t, 5> off = sizes;
        off[record] += 8;
        EXPECT_FALSE(ConvDdd::gridOfRecordSizes(off).has_value()) << "record " << record << " one number too long";
        off = sizes;
        off[record] -= 8;
        EXPECT_FALSE(ConvDdd::gridOfRecordSizes(off).has_value()) << "record " << record << " one number too short";
        off = sizes;
        off[record] += 4;
        EXPECT_FALSE(ConvDdd::gridOfRecordSizes(off).has_value()) << "record " << record << " not a whole number of doubles";
    }
    std::array<uint64_t, 5> swapped = sizes;
    std::swap(swapped[0], swapped[3]);
    EXPECT_FALSE(ConvDdd::gridOfRecordSizes(swapped).has_value()) << "x velocity and temperature swapped";

    std::array<uint64_t, 5> transposed = sizes;
    std::swap(transposed[0], transposed[1]);
    const std::optional<XYZ<int>> transposedGrid = ConvDdd::gridOfRecordSizes(transposed);
    ASSERT_TRUE(transposedGrid.has_value()) << "the x and y velocity sizes swapped are those of the grid with x and y exchanged";
    EXPECT_TRUE(transposedGrid->x == 5 && transposedGrid->y == 4 && transposedGrid->z == 6);
    EXPECT_FALSE(ConvDdd::gridOfRecordSizes({0, 0, 0, 0, 0}).has_value());
    EXPECT_FALSE(ConvDdd::gridOfRecordSizes(originalsRecordBytes(0, 0, 0)).has_value()) << "a grid of no intervals is not a grid";
    EXPECT_FALSE(ConvDdd::gridOfRecordSizes(originalsRecordBytes(0, 3, 3)).has_value()) << "nor is one with no intervals along one axis";
    EXPECT_FALSE(ConvDdd::gridOfRecordSizes(originalsRecordBytes(3, 3, 0)).has_value());
    EXPECT_FALSE(ConvDdd::gridOfRecordSizes({8, 16, 24, 32, 40}).has_value());

    std::array<uint64_t, 5> singlePrecision = sizes;
    for (uint64_t& size : singlePrecision) size /= 2;
    EXPECT_FALSE(ConvDdd::gridOfRecordSizes(singlePrecision).has_value()) << "4-byte numbers";
}

TEST(ConvDddTest, AFileWithOnlyTheFirstFiveRecordsHasNoOldLevelAndNoClock) {
    const auto directory = scratch();
    const StaggeredGrid grid = gridOf(3, 4, 2);
    const WallBoundaries boundaries(BoundaryKind::Dirichlet, BoundaryKind::Neumann, BoundaryKind::Neumann);
    const CheckpointData<double> data = patternedData<double>(grid);
    const std::string full = writeConvDdd(directory, "full.ddd", boundaries, data);
    const std::string five = (directory / "five.ddd").string();
    writeBytes(five, firstRecordsOf(bytesOf(full), 5));

    const ConvDdd::Contents file = ConvDdd::read(five);
    EXPECT_EQ(file.intervals.x, 3);
    EXPECT_EQ(file.intervals.y, 4);
    EXPECT_EQ(file.intervals.z, 2);
    EXPECT_FALSE(file.old.has_value());
    EXPECT_FALSE(file.hasClock);
    EXPECT_EQ(file.clock, 0.0);
    EXPECT_TRUE(file.pressure.cells == data.pressure.cells);
    EXPECT_TRUE(file.current.temperature.cells == paddedArray(data.current.temperature, &boundaries));
    EXPECT_TRUE(file.current.velocity[2].cells == paddedArray(data.current.velocity[2], nullptr));
}

TEST(ConvDddTest, WritingReplacesAnExistingFileAndLeavesNoPartialFile) {
    const auto directory = scratch();
    const StaggeredGrid grid = gridOf(2, 2, 2);
    const WallBoundaries boundaries = WallBoundaries::fill(BoundaryKind::Dirichlet);
    const std::string path = (directory / "replaced.ddd").string();
    writeBytes(path, std::vector<char>(100, 'x'));
    ConvDdd::write<double>(path, boundaries, patternedData<double>(grid));
    EXPECT_EQ(ConvDdd::read(path).intervals.x, 2);
    EXPECT_FALSE(std::filesystem::exists(path + ".partial"));
}

TEST(ConvDddTest, WritingToAMissingDirectoryThrowsAndLeavesNothingBehind) {
    const auto directory = scratch();
    const std::string path = (directory / "missing_subdirectory" / "Conv.ddd").string();
    EXPECT_THROW(ConvDdd::write<double>(path, WallBoundaries::fill(BoundaryKind::Dirichlet), patternedData<double>(gridOf(2, 2, 2))), std::runtime_error);
    EXPECT_FALSE(std::filesystem::exists(path));
}

TEST(ConvDddTest, AnArrayTooLongForOneFortranRecordIsRefusedBeforeAnythingIsWritten) {
    const auto directory = scratch();
    const std::string path = (directory / "too_large.ddd").string();
    writeBytes(path, std::vector<char>(100, 'x'));
    const std::vector<char> before = bytesOf(path);

    /* 643 intervals along each axis make the temperature's 646 x 646 x 646 doubles 2156689088 bytes, over the 2147483639 a record can hold.
       The fields are given extents and no cells, because the refusal must come before any cell is read. */
    const auto fieldOf = [](int x, int y, int z) { return HostField<double>{{}, XYZ<int>(x, y, z)}; };
    const int n = 643;
    const HostFlow<double> flow{fieldOf(n + 1, n + 1, n + 1), {fieldOf(n, n + 1, n + 1), fieldOf(n + 1, n, n + 1), fieldOf(n + 1, n + 1, n)}};
    const CheckpointData<double> huge{flow, fieldOf(n + 1, n + 1, n + 1), flow, 0.0};
    const std::string message = errorMessage([&] { ConvDdd::write<double>(path, WallBoundaries::fill(BoundaryKind::Neumann), huge); });
    EXPECT_TRUE(contains(message, "temperature array is 2156689088 bytes")) << message;
    EXPECT_TRUE(contains(message, "checkpoint.cfdc")) << message;
    EXPECT_TRUE(bytesOf(path) == before) << "the file that was there must be untouched";
    EXPECT_FALSE(std::filesystem::exists(path + ".partial"));
}

TEST(ConvDddTest, ReadThrowsWhenTheFileDoesNotExistOrIsEmpty) {
    const auto directory = scratch();
    EXPECT_TRUE(contains(errorMessage([&] { ConvDdd::read((directory / "absent.ddd").string()); }), "could not open"));
    const std::string empty = (directory / "empty.ddd").string();
    writeBytes(empty, {});
    EXPECT_TRUE(contains(errorMessage([&] { ConvDdd::read(empty); }), "is empty"));
}

TEST(ConvDddTest, ReadSaysWhenTheFileIsNotAFortranFile) {
    const auto directory = scratch();
    const std::string text = (directory / "text.ddd").string();
    writeBytes(text, std::vector<char>(200, 'A'));
    const std::string message = errorMessage([&] { ConvDdd::read(text); });
    EXPECT_TRUE(contains(message, "is not a Fortran unformatted file")) << message;

    const std::string stray = (directory / "stray.ddd").string();
    std::vector<char> bytes = fortranRecord(numbersOf(3, 1.0));
    bytes.insert(bytes.end(), {'a', 'b'});
    writeBytes(stray, bytes);
    EXPECT_TRUE(contains(errorMessage([&] { ConvDdd::read(stray); }), "2 stray bytes")) << errorMessage([&] { ConvDdd::read(stray); });
}

TEST(ConvDddTest, ReadSaysWhenTheFileWasWrittenInTheOtherByteOrder) {
    const auto directory = scratch();
    const std::string path = (directory / "swapped.ddd").string();
    std::vector<char> bytes;
    for (size_t record = 0; record < 3; ++record) {
        const std::vector<char> one = fortranRecord(numbersOf(5, 2.0), true);
        bytes.insert(bytes.end(), one.begin(), one.end());
    }
    writeBytes(path, bytes);
    const std::string message = errorMessage([&] { ConvDdd::read(path); });
    EXPECT_TRUE(contains(message, "opposite byte order")) << message;
}

TEST(ConvDddTest, ReadSaysWhereAFileWasCutShort) {
    const auto directory = scratch();
    const std::string whole = writeConvDdd(directory, "whole.ddd", WallBoundaries::fill(BoundaryKind::Neumann), patternedData<double>(gridOf(3, 3, 3)));
    const std::vector<char> bytes = bytesOf(whole);
    const std::string cut = (directory / "cut.ddd").string();

    writeBytes(cut, std::vector<char>(bytes.begin(), bytes.begin() + (std::ptrdiff_t)(bytes.size() / 2)));
    const std::string middle = errorMessage([&] { ConvDdd::read(cut); });
    EXPECT_TRUE(contains(middle, "ends in the middle of record")) << middle;
    EXPECT_TRUE(contains(middle, "cut short")) << middle;

    writeBytes(cut, std::vector<char>(bytes.begin(), bytes.end() - 1));
    EXPECT_TRUE(contains(errorMessage([&] { ConvDdd::read(cut); }), "ends in the middle of record 10")) << errorMessage([&] { ConvDdd::read(cut); });
}

TEST(ConvDddTest, ReadSaysWhenARecordsTwoMarkersDisagree) {
    const auto directory = scratch();
    const std::string path = (directory / "marker.ddd").string();
    std::vector<char> bytes = fortranRecord(numbersOf(4, 1.0));
    const std::vector<char> second = fortranRecord(numbersOf(4, 1.0), false, 8);
    bytes.insert(bytes.end(), second.begin(), second.end());
    const std::vector<char> third = fortranRecord(numbersOf(4, 1.0));
    bytes.insert(bytes.end(), third.begin(), third.end());
    writeBytes(path, bytes);
    const std::string message = errorMessage([&] { ConvDdd::read(path); });
    EXPECT_TRUE(contains(message, "record 2")) << message;
    EXPECT_TRUE(contains(message, "opens with the length 32 and closes with 40")) << message;
}

TEST(ConvDddTest, ReadRefusesARecordSplitIntoPiecesAsFortranDoesForARecordOverTwoGiB) {
    const auto directory = scratch();
    const std::string path = (directory / "split.ddd").string();
    std::vector<char> bytes = fortranRecord(numbersOf(4, 1.0));
    const uint32_t splitMarker = 0x80000010u;
    std::vector<char> marker(sizeof(splitMarker));
    std::memcpy(marker.data(), &splitMarker, sizeof(splitMarker));
    bytes.insert(bytes.end(), marker.begin(), marker.end());
    bytes.insert(bytes.end(), 16, 'x');
    writeBytes(path, bytes);
    const std::string message = errorMessage([&] { ConvDdd::read(path); });
    EXPECT_TRUE(contains(message, "split into pieces")) << message;
    EXPECT_TRUE(contains(message, "checkpoint.cfdc")) << message;
}

TEST(ConvDddTest, ReadSaysSoWhenTheFirstRecordIsSplitIntoPiecesOrTheFileIsNotFortranAtAll) {
    const auto directory = scratch();
    const std::string path = (directory / "split_first.ddd").string();
    const uint32_t splitMarker = 0x80000009u;
    std::vector<char> bytes(sizeof(splitMarker));
    std::memcpy(bytes.data(), &splitMarker, sizeof(splitMarker));
    bytes.insert(bytes.end(), 64, 'x');
    writeBytes(path, bytes);
    const std::string message = errorMessage([&] { ConvDdd::read(path); });
    EXPECT_TRUE(contains(message, "is not a Fortran unformatted file")) << message;
    EXPECT_TRUE(contains(message, "over 2 GiB")) << message;
    EXPECT_TRUE(contains(message, "checkpoint.cfdc")) << message;
}

TEST(ConvDddTest, ReadSaysHowManyRecordsAFileHoldsWhenThatIsNeitherFiveNorTen) {
    const auto directory = scratch();
    const std::string whole = writeConvDdd(directory, "whole.ddd", WallBoundaries::fill(BoundaryKind::Neumann), patternedData<double>(gridOf(2, 3, 2)));
    const std::vector<char> bytes = bytesOf(whole);
    for (size_t count : {size_t(1), size_t(4), size_t(6), size_t(9)}) {
        const std::string path = (directory / ("records_" + std::to_string(count) + ".ddd")).string();
        writeBytes(path, firstRecordsOf(bytes, count));
        const std::string message = errorMessage([&] { ConvDdd::read(path); });
        EXPECT_TRUE(contains(message, "holds " + std::to_string(count) + " records")) << count << ": " << message;
    }
}

TEST(ConvDddTest, ReadSaysWhenTheFirstFiveRecordSizesFitNoGrid) {
    const auto directory = scratch();
    const std::string path = (directory / "no_grid.ddd").string();
    std::vector<char> bytes;
    for (size_t numbers : {size_t(1), size_t(2), size_t(3), size_t(4), size_t(5)}) {
        const std::vector<char> record = fortranRecord(numbersOf(numbers, 0.5));
        bytes.insert(bytes.end(), record.begin(), record.end());
    }
    writeBytes(path, bytes);
    const std::string message = errorMessage([&] { ConvDdd::read(path); });
    EXPECT_TRUE(contains(message, "8, 16, 24, 32 and 40 bytes")) << message;
    EXPECT_TRUE(contains(message, "no grid")) << message;
}

TEST(ConvDddTest, ReadSaysWhenTheOldLevelOrTheClockHasTheWrongSize) {
    const auto directory = scratch();
    const std::string whole = writeConvDdd(directory, "whole.ddd", WallBoundaries::fill(BoundaryKind::Neumann), patternedData<double>(gridOf(2, 2, 2)));
    const std::vector<char> bytes = bytesOf(whole);
    const std::vector<RawRecord> records = parseRecords(whole);

    std::vector<char> badClock = firstRecordsOf(bytes, 9);
    const std::vector<char> twoNumbers = fortranRecord(numbersOf(2, 1.0));
    badClock.insert(badClock.end(), twoNumbers.begin(), twoNumbers.end());
    const std::string clockPath = (directory / "bad_clock.ddd").string();
    writeBytes(clockPath, badClock);
    const std::string clockMessage = errorMessage([&] { ConvDdd::read(clockPath); });
    EXPECT_TRUE(contains(clockMessage, "record 10")) << clockMessage;
    EXPECT_TRUE(contains(clockMessage, "the clock")) << clockMessage;

    std::vector<char> badOld = firstRecordsOf(bytes, 5);
    for (size_t numbers : {records[0].numbers.size() - 1, records[1].numbers.size(), records[2].numbers.size(), records[3].numbers.size(), size_t(1)}) {
        const std::vector<char> record = fortranRecord(numbersOf(numbers, 1.0));
        badOld.insert(badOld.end(), record.begin(), record.end());
    }
    const std::string oldPath = (directory / "bad_old.ddd").string();
    writeBytes(oldPath, badOld);
    const std::string oldMessage = errorMessage([&] { ConvDdd::read(oldPath); });
    EXPECT_TRUE(contains(oldMessage, "record 6")) << oldMessage;
    EXPECT_TRUE(contains(oldMessage, "the old x velocity")) << oldMessage;
}

TEST(ConvDddTest, ArraysReadHaveTheOriginalsDimensionsOnGridsWithDifferentIntervalsPerAxis) {
    const auto directory = scratch();
    const WallBoundaries boundaries = WallBoundaries::fill(BoundaryKind::Neumann);
    for (const StaggeredGrid& grid : {gridOf(3, 3, 3), gridOf(2, 5, 3), gridOf(6, 2, 2)}) {
        const ConvDdd::Contents file = ConvDdd::read(writeConvDdd(directory, "grid.ddd", boundaries, patternedData<double>(grid)));
        const int nx = grid.intervals.x, ny = grid.intervals.y, nz = grid.intervals.z;
        EXPECT_TRUE(file.intervals.x == nx && file.intervals.y == ny && file.intervals.z == nz);
        EXPECT_EQ(cellsOf(file.current.velocity[0].extents), (size_t)(nx + 2) * (ny + 3) * (nz + 3));
        EXPECT_EQ(cellsOf(file.current.velocity[1].extents), (size_t)(nx + 3) * (ny + 2) * (nz + 3));
        EXPECT_EQ(cellsOf(file.current.velocity[2].extents), (size_t)(nx + 3) * (ny + 3) * (nz + 2));
        EXPECT_EQ(cellsOf(file.current.temperature.extents), (size_t)(nx + 3) * (ny + 3) * (nz + 3));
        EXPECT_EQ(cellsOf(file.pressure.extents), (size_t)(nx + 1) * (ny + 1) * (nz + 1));
    }
}
