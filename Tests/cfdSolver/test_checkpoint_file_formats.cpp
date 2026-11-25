/**
 * @file test_checkpoint_file_formats.cpp
 * @brief GoogleTest suite for the parts of the checkpoint file that test_checkpoint_io.cpp leaves alone: reading a file of the other
 * precision, measuring a file without reading it, reading a file whose grid is not known beforehand, the length a complete file
 * has, and the way every file this program writes is replaced only when the new one is whole.
 *
 * The checkpoint is what a long run is resumed from, so each way it can be damaged must end in a message that says what is
 * wrong with the file, and never in a half-read run.
 */
#include <gtest/gtest.h>
#include "setup/CheckpointIO.h"
#include "setup/ReplacingWrite.h"
#include "CfdTestHelpers.h"
#include "GoldenSupport.h"
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

/// @return The grid of nx by ny by nz intervals.
StaggeredGrid gridOf(int nx, int ny, int nz) {
    SimulationConfig config;
    config.gridIntervals = XYZ<int>(nx, ny, nz);
    return StaggeredGrid(config);
}

/// @return Data whose every value tells which array and which position it belongs to.
template<typename Real>
CheckpointData<Real> patternedData(const StaggeredGrid& grid) {
    CheckpointData<Real> data = CheckpointData<Real>::zeros(grid);
    Real tag = Real(1);
    data.forEachArray([&](const char*, HostField<Real>& array) {
        for (size_t i = 0; i < array.cells.size(); ++i) array.cells[i] = tag + Real(1e-3) * Real(i) + Real(1e-9) * Real(i);
        tag += Real(1);
    });
    data.elapsedTime = Real(123.456789012345);
    return data;
}

/// @brief Fails unless every array has the same extents and the same values, bit for bit, and the times are equal.
template<typename Real>
void expectEqual(const CheckpointData<Real>& expected, const CheckpointData<Real>& actual) {
    std::vector<std::pair<std::string, const HostField<Real>*>> expectedArrays, actualArrays;
    expected.forEachArray([&](const char* label, const HostField<Real>& array) { expectedArrays.emplace_back(label, &array); });
    actual.forEachArray([&](const char* label, const HostField<Real>& array) { actualArrays.emplace_back(label, &array); });
    ASSERT_EQ(expectedArrays.size(), actualArrays.size());
    for (size_t array = 0; array < expectedArrays.size(); ++array) {
        EXPECT_TRUE(expectedArrays[array].second->cells == actualArrays[array].second->cells) << expectedArrays[array].first;
        EXPECT_EQ(expectedArrays[array].second->extents.x, actualArrays[array].second->extents.x) << expectedArrays[array].first;
        EXPECT_EQ(expectedArrays[array].second->extents.y, actualArrays[array].second->extents.y) << expectedArrays[array].first;
        EXPECT_EQ(expectedArrays[array].second->extents.z, actualArrays[array].second->extents.z) << expectedArrays[array].first;
    }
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

/// @return A new scratch directory.
std::filesystem::path scratch() { return cfd_golden::uniqueRunDirectory("checkpoint_formats"); }

/// @return Everything in the file, as bytes.
std::string contentsOf(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

/// @brief Replaces the file's contents with `text`.
void overwrite(const std::string& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << text;
}

/// @brief Adds `text` to the end of the file.
void append(const std::string& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary | std::ios::app);
    out << text;
}

/// @brief Writes a checkpoint header, and nothing after it.
void writeOnlyAHeader(const std::string& path, uint32_t magic, int nx, int ny, int nz) {
    std::ofstream out(path, std::ios::binary);
    const CheckpointHeader header{magic, XYZ<int32_t>(nx, ny, nz)};
    out.write(reinterpret_cast<const char*>(&header), sizeof(header));
}

} // namespace

// ------------------------------------------------------------------------------------------------------------------
// Precision
// ------------------------------------------------------------------------------------------------------------------

TEST(CheckpointFileTest, ADoublePrecisionFileIsReadByASinglePrecisionRunAsTheRoundedNumbers) {
    const StaggeredGrid grid = gridOf(4, 3, 5);
    const std::string path = (scratch() / "double.bin").string();
    const CheckpointData<double> written = patternedData<double>(grid);
    CheckpointIO::writeData<double>(path, grid, written);
    const CheckpointData<float> read = CheckpointIO::readData<float>(path, grid);
    expectEqual(written.convertedTo<float>(), read);
    EXPECT_NE((double)read.elapsedTime, written.elapsedTime) << "the pattern was chosen so that single precision cannot hold it, which proves the numbers were rounded and not reinterpreted";
}

TEST(CheckpointFileTest, ASinglePrecisionFileIsReadByADoublePrecisionRunExactly) {
    const StaggeredGrid grid = gridOf(4, 3, 5);
    const std::string path = (scratch() / "single.bin").string();
    const CheckpointData<float> written = patternedData<float>(grid);
    CheckpointIO::writeData<float>(path, grid, written);
    const CheckpointData<double> read = CheckpointIO::readData<double>(path, grid);
    expectEqual(written.convertedTo<double>(), read);
    EXPECT_EQ(read.elapsedTime, (double)written.elapsedTime);
}

TEST(CheckpointFileTest, TheLengthOfACompleteFileIsWhatSizeInBytesSaysForBothPrecisions) {
    const StaggeredGrid fixed = gridOf(4, 3, 5);
    EXPECT_EQ(CheckpointIO::sizeInBytes(fixed, 8), 16u + 933u * 8u) << "16 header bytes; 3 x 120 cell-centred, 2 x (96 + 90 + 100) velocity and 1 time number";
    EXPECT_EQ(CheckpointIO::sizeInBytes(fixed, 4), 16u + 933u * 4u);
    const auto directory = scratch();
    int index = 0;
    for (const StaggeredGrid& grid : {gridOf(2, 2, 2), gridOf(7, 3, 2), gridOf(3, 8, 5)}) {
        const std::string path = (directory / ("sized_" + std::to_string(index++) + ".bin")).string();
        CheckpointIO::writeData<double>(path, grid, patternedData<double>(grid));
        EXPECT_EQ(std::filesystem::file_size(path), CheckpointIO::sizeInBytes(grid, 8));
        CheckpointIO::writeData<float>(path, grid, patternedData<float>(grid));
        EXPECT_EQ(std::filesystem::file_size(path), CheckpointIO::sizeInBytes(grid, 4));
    }
}

TEST(CheckpointFileTest, AFileLongerThanAnyCompleteCheckpointIsRefusedAndTheMessageNamesBothLengthsItCouldHave) {
    const StaggeredGrid grid = gridOf(4, 3, 5);
    const std::string path = (scratch() / "long.bin").string();
    CheckpointIO::writeData<double>(path, grid, patternedData<double>(grid));
    append(path, "x");
    for (const std::string& message : {errorMessage([&] { CheckpointIO::readData<double>(path, grid); }), errorMessage([&] { CheckpointIO::readData<float>(path, grid); })}) {
        EXPECT_TRUE(contains(message, "holds 7481 bytes")) << message;
        EXPECT_TRUE(contains(message, "4x3x5 grid is 7480 bytes in double precision or 3748 in single precision")) << message;
        EXPECT_TRUE(contains(message, "damaged")) << message;
    }
}

TEST(CheckpointFileTest, AFileCutShortIsRefusedByNamingTheArrayWhereItEndsOrTheLengthsItCouldHave) {
    const StaggeredGrid grid = gridOf(4, 3, 5);
    const std::string path = (scratch() / "short.bin").string();
    CheckpointIO::writeData<double>(path, grid, patternedData<double>(grid));
    std::filesystem::resize_file(path, std::filesystem::file_size(path) - 1);
    EXPECT_TRUE(contains(errorMessage([&] { CheckpointIO::readData<double>(path, grid); }), "'elapsed time'"))
        << "a double precision run reads a file as long as its own and finds the end of it";
    const std::string message = errorMessage([&] { CheckpointIO::readData<float>(path, grid); });
    EXPECT_TRUE(contains(message, "holds 7479 bytes")) << message;
    EXPECT_TRUE(contains(message, "7480 bytes in double precision or 3748 in single precision")) << "a single precision run sees a file longer than its own and says what lengths a complete file has: " << message;
}

// ------------------------------------------------------------------------------------------------------------------
// Measuring a file without reading it
// ------------------------------------------------------------------------------------------------------------------

TEST(CheckpointFileTest, InspectNamesTheGridAndThePrecisionFromTheHeaderAndTheLength) {
    const StaggeredGrid grid = gridOf(4, 3, 5);
    const auto directory = scratch();
    const std::string doublePath = (directory / "double.bin").string();
    const std::string singlePath = (directory / "single.bin").string();
    CheckpointIO::writeData<double>(doublePath, grid, patternedData<double>(grid));
    CheckpointIO::writeData<float>(singlePath, grid, patternedData<float>(grid));
    const CheckpointFileInfo inDouble = CheckpointIO::inspect(doublePath);
    EXPECT_EQ(inDouble.intervals.x, 4);
    EXPECT_EQ(inDouble.intervals.y, 3);
    EXPECT_EQ(inDouble.intervals.z, 5);
    EXPECT_EQ(inDouble.bytesPerNumber, 8);
    const CheckpointFileInfo inSingle = CheckpointIO::inspect(singlePath);
    EXPECT_EQ(inSingle.intervals.x, 4);
    EXPECT_EQ(inSingle.intervals.y, 3);
    EXPECT_EQ(inSingle.intervals.z, 5);
    EXPECT_EQ(inSingle.bytesPerNumber, 4);
}

TEST(CheckpointFileTest, InspectReportsAFileOfTheWrongLengthAsFittingNeitherPrecision) {
    const StaggeredGrid grid = gridOf(4, 3, 5);
    const std::string path = (scratch() / "damaged.bin").string();
    CheckpointIO::writeData<double>(path, grid, patternedData<double>(grid));
    append(path, "x");
    EXPECT_EQ(CheckpointIO::inspect(path).bytesPerNumber, 0) << "one byte too many";
    std::filesystem::resize_file(path, std::filesystem::file_size(path) - 2);
    EXPECT_EQ(CheckpointIO::inspect(path).bytesPerNumber, 0) << "one byte too few";
    std::filesystem::resize_file(path, CheckpointIO::sizeInBytes(grid, 4));
    EXPECT_EQ(CheckpointIO::inspect(path).bytesPerNumber, 4) << "a double file cut to the single length reads as single: the length is all that tells them apart";
    EXPECT_EQ(CheckpointIO::inspect(path).intervals.x, 4);
}

TEST(CheckpointFileTest, InspectRefusesAFileThatDoesNotStartLikeACheckpointAndSaysWhy) {
    const auto directory = scratch();
    const std::string missing = (directory / "missing.bin").string();
    EXPECT_TRUE(contains(errorMessage([&] { CheckpointIO::inspect(missing); }), "could not open " + missing + " for reading"));

    const std::string wrongMagic = (directory / "wrong_magic.bin").string();
    writeOnlyAHeader(wrongMagic, 0xDEADBEEFu, 4, 3, 5);
    EXPECT_TRUE(contains(errorMessage([&] { CheckpointIO::inspect(wrongMagic); }), wrongMagic + " is not a valid checkpoint file"));

    const std::string tiny = (directory / "tiny.bin").string();
    overwrite(tiny, "CFDC");
    EXPECT_TRUE(contains(errorMessage([&] { CheckpointIO::inspect(tiny); }), tiny + " is not a valid checkpoint file")) << "shorter than the header";

    const std::string empty = (directory / "empty.bin").string();
    overwrite(empty, "");
    EXPECT_TRUE(contains(errorMessage([&] { CheckpointIO::inspect(empty); }), empty + " is not a valid checkpoint file"));

    const std::string zeroExtent = (directory / "zero_extent.bin").string();
    writeOnlyAHeader(zeroExtent, kCheckpointMagic, 0, 3, 5);
    EXPECT_TRUE(contains(errorMessage([&] { CheckpointIO::inspect(zeroExtent); }), "its header names the grid 0x3x5"));

    const std::string negativeExtent = (directory / "negative_extent.bin").string();
    writeOnlyAHeader(negativeExtent, kCheckpointMagic, 4, 3, -5);
    EXPECT_TRUE(contains(errorMessage([&] { CheckpointIO::inspect(negativeExtent); }), "its header names the grid 4x3x-5"));
}

// ------------------------------------------------------------------------------------------------------------------
// A file whose grid is not known beforehand
// ------------------------------------------------------------------------------------------------------------------

TEST(CheckpointFileTest, ReadingAFileOfAnyGridReturnsItsOwnGridsArraysWithoutBeingTold) {
    const auto directory = scratch();
    int index = 0;
    for (const StaggeredGrid& grid : {gridOf(2, 2, 2), gridOf(5, 3, 4), gridOf(3, 7, 2)}) {
        const std::string path = (directory / ("any_" + std::to_string(index++) + ".bin")).string();
        CheckpointIO::writeData<double>(path, grid, patternedData<double>(grid));
        const CheckpointData<double> read = CheckpointIO::readDataOfAnyGrid<double>(path);
        expectEqual(patternedData<double>(grid), read);
        EXPECT_EQ(read.pressure.extents.x, grid.cellCentred().x);
        EXPECT_EQ(read.pressure.extents.y, grid.cellCentred().y);
        EXPECT_EQ(read.pressure.extents.z, grid.cellCentred().z);
        EXPECT_EQ(read.current.velocity[1].extents.y, grid.velocity(1).y);
    }
}

TEST(CheckpointFileTest, ReadingAFileOfAnyGridConvertsItToTheRunsPrecision) {
    const StaggeredGrid grid = gridOf(5, 3, 4);
    const auto directory = scratch();
    const std::string singlePath = (directory / "single.bin").string();
    const std::string doublePath = (directory / "double.bin").string();
    CheckpointIO::writeData<float>(singlePath, grid, patternedData<float>(grid));
    CheckpointIO::writeData<double>(doublePath, grid, patternedData<double>(grid));
    expectEqual(patternedData<float>(grid).convertedTo<double>(), CheckpointIO::readDataOfAnyGrid<double>(singlePath));
    expectEqual(patternedData<double>(grid).convertedTo<float>(), CheckpointIO::readDataOfAnyGrid<float>(doublePath));
}

TEST(CheckpointFileTest, ReadingAFileOfAnyGridRefusesADamagedFileAndNamesTheLengthsItShouldHave) {
    const StaggeredGrid grid = gridOf(4, 3, 5);
    const std::string path = (scratch() / "damaged.bin").string();
    CheckpointIO::writeData<double>(path, grid, patternedData<double>(grid));
    std::filesystem::resize_file(path, std::filesystem::file_size(path) - 100);
    const std::string message = errorMessage([&] { CheckpointIO::readDataOfAnyGrid<double>(path); });
    EXPECT_TRUE(contains(message, "holds 7380 bytes")) << message;
    EXPECT_TRUE(contains(message, "4x3x5 grid, which its header names, is 7480 bytes in double precision or 3748 in single precision")) << message;
    EXPECT_TRUE(contains(message, "damaged or was cut short")) << message;
}

TEST(CheckpointFileTest, ReadingAFileOfAnyGridPassesOnTheProblemsOfAFileThatIsNotACheckpoint) {
    const std::string path = (scratch() / "not_a_checkpoint.bin").string();
    overwrite(path, "this is not a checkpoint, however long it is");
    EXPECT_TRUE(contains(errorMessage([&] { CheckpointIO::readDataOfAnyGrid<double>(path); }), "is not a valid checkpoint file"));
    EXPECT_TRUE(contains(errorMessage([&] { CheckpointIO::readDataOfAnyGrid<double>(path + ".missing"); }), "could not open"));
}

// ------------------------------------------------------------------------------------------------------------------
// Files are replaced only when the new one is whole
// ------------------------------------------------------------------------------------------------------------------

TEST(ReplacingWriteTest, AFinishedWriteLeavesTheNewFileAndNoPartialFile) {
    const std::string path = (scratch() / "checkpoint.cfdc").string();
    writeReplacing(path, [](std::ofstream& out) { out << "first"; });
    EXPECT_EQ(contentsOf(path), "first");
    EXPECT_FALSE(std::filesystem::exists(path + ".partial"));
    writeReplacing(path, [](std::ofstream& out) { out << "second, which is longer"; });
    EXPECT_EQ(contentsOf(path), "second, which is longer") << "the new file replaces the old one";
    writeReplacing(path, [](std::ofstream& out) { out << "3rd"; });
    EXPECT_EQ(contentsOf(path), "3rd") << "and a shorter one leaves nothing of the longer one";
    EXPECT_FALSE(std::filesystem::exists(path + ".partial"));
}

TEST(ReplacingWriteTest, AWriteThatFailsPartwayLeavesThePreviousFileUntouchedAndNoPartialFile) {
    const std::string path = (scratch() / "checkpoint.cfdc").string();
    overwrite(path, "the last good checkpoint");
    const std::string message = errorMessage([&] {
        writeReplacing(path, [](std::ofstream& out) {
            out << "half of the new fi";
            throw std::runtime_error("the solver stopped");
        });
    });
    EXPECT_EQ(message, "the solver stopped") << "the reason the writer gave is the reason the caller hears";
    EXPECT_EQ(contentsOf(path), "the last good checkpoint");
    EXPECT_FALSE(std::filesystem::exists(path + ".partial"));
}

TEST(ReplacingWriteTest, AStreamThatFailsIsReportedAsAFullDiskAndLeavesThePreviousFile) {
    const std::string path = (scratch() / "checkpoint.cfdc").string();
    overwrite(path, "the last good checkpoint");
    const std::string message = errorMessage([&] {
        writeReplacing(path, [](std::ofstream& out) {
            out << "some bytes";
            out.setstate(std::ios::failbit);
        });
    });
    EXPECT_TRUE(contains(message, "failed partway through; the disk may be full")) << message;
    EXPECT_TRUE(contains(message, path + ".partial")) << message;
    EXPECT_EQ(contentsOf(path), "the last good checkpoint");
    EXPECT_FALSE(std::filesystem::exists(path + ".partial"));
}

TEST(ReplacingWriteTest, APartialFileLeftByAnEarlierCrashIsReplacedAndNotAddedTo) {
    const std::string path = (scratch() / "checkpoint.cfdc").string();
    overwrite(path + ".partial", "junk left behind by a run that was killed, and longer than the new file");
    writeReplacing(path, [](std::ofstream& out) { out << "fresh"; });
    EXPECT_EQ(contentsOf(path), "fresh");
    EXPECT_FALSE(std::filesystem::exists(path + ".partial"));
}

TEST(ReplacingWriteTest, AMissingDirectoryIsReportedByTheFileThatCouldNotBeOpened) {
    const std::string path = (scratch() / "no_such_directory" / "checkpoint.cfdc").string();
    const std::string message = errorMessage([&] { writeReplacing(path, [](std::ofstream& out) { out << "x"; }); });
    EXPECT_TRUE(contains(message, "could not open " + path + ".partial for writing")) << message;
}

TEST(ReplacingWriteTest, AFileThatCannotBeReplacedIsReportedAndTheTemporaryFileRemoved) {
    const auto directory = scratch();
    const std::string path = (directory / "in_the_way").string();
    std::filesystem::create_directory(path);
    overwrite(path + "/inside.txt", "a directory stands where the file should go");
    const std::string message = errorMessage([&] { writeReplacing(path, [](std::ofstream& out) { out << "x"; }); });
    EXPECT_TRUE(contains(message, "could not move " + path + ".partial to " + path)) << message;
    EXPECT_FALSE(std::filesystem::exists(path + ".partial"));
    EXPECT_TRUE(std::filesystem::is_directory(path));
}

TEST(ReplacingWriteTest, AnInterruptedCheckpointLeavesThePreviousCheckpointReadable) {
    const StaggeredGrid grid = gridOf(4, 3, 5);
    const std::string path = (scratch() / "checkpoint.cfdc").string();
    const CheckpointData<double> good = patternedData<double>(grid);
    CheckpointIO::writeData<double>(path, grid, good);
    const std::string before = contentsOf(path);
    const std::string message = errorMessage([&] {
        writeReplacing(path, [&](std::ofstream& out) {
            out << "CFDC and then the process was killed";
            throw std::runtime_error("killed");
        });
    });
    EXPECT_EQ(message, "killed");
    EXPECT_EQ(contentsOf(path), before);
    expectEqual(good, CheckpointIO::readData<double>(path, grid));
}
