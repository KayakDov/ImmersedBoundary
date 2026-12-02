/**
 * @file test_tecplot_write_errors.cpp
 * @brief GoogleTest verification that the Tecplot text writers, which write the field snapshots and the amplitudes file, report a file
 * that they could not write completely, and say which file it was.
 *
 * A write to a full disk reports nothing when it is made: the text waits in a buffer, and the failure comes when the buffer is
 * emptied. Linux has a device for testing this, /dev/full, which opens for writing like any file and refuses every byte with "no
 * space left on device". The tests that use it skip themselves where there is no such device.
 */
#include <gtest/gtest.h>
#include <unistd.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "output/Tecplot.h"

namespace {

/// @return Whether `text` contains `part`.
bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

/// @return Whether the device that refuses every write exists here.
bool hasFullDevice() { return std::filesystem::exists("/dev/full"); }

/// @brief A folder in the temporary directory that is emptied and removed when the object goes.
class TemporaryFolder {
public:
    TemporaryFolder() : path_(std::filesystem::temp_directory_path() / ("cfd_tecplot_write_errors_test_" + std::to_string(::getpid()))) {
        std::filesystem::remove_all(path_);
        std::filesystem::create_directories(path_);
    }
    ~TemporaryFolder() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }
    TemporaryFolder(const TemporaryFolder&) = delete;
    TemporaryFolder& operator=(const TemporaryFolder&) = delete;

    /// @return The path of the folder or file `name` inside this one.
    std::filesystem::path inside(const std::string& name) const { return path_ / name; }

private:
    std::filesystem::path path_;
};

/// @return A block of 3 x 2 x 2 points.
template<typename Real>
GridAxes<Real> smallAxes() {
    return GridAxes<Real>(std::vector<Real>{(Real)0.0, (Real)0.5, (Real)1.0}, std::vector<Real>{(Real)0.0, (Real)1.0}, std::vector<Real>{(Real)0.0, (Real)1.0});
}

/// @return One value for each of the 12 points of smallAxes().
template<typename Real>
std::vector<Real> valuesOfTwelvePoints() {
    std::vector<Real> values;
    for (int point = 0; point < 12; ++point) values.push_back((Real)(0.25 * (point + 1)));
    return values;
}

/**
 * @brief Expects `write` to throw a runtime error that names `path` and says what went wrong.
 * @param write The write that should fail.
 * @param path The file the write was given.
 */
template<typename Write>
void expectTheWriteFailsNamingTheFile(Write&& write, const std::string& path) {
    try {
        write();
        FAIL() << "the write to " << path << " reported nothing";
    } catch (const std::runtime_error& failure) {
        EXPECT_TRUE(contains(failure.what(), path)) << failure.what();
        EXPECT_TRUE(contains(failure.what(), "could not write all of") || contains(failure.what(), "could not open")) << failure.what();
    }
}

} // namespace

/// A scalar file on a full disk is reported, in both precisions, and the message names the file and the likely cause.
TEST(TecplotWriteErrorsTest, AScalarFileThatCannotBeWrittenCompletelyIsReported) {
    if (!hasFullDevice()) GTEST_SKIP() << "needs /dev/full";
    try {
        Tecplot::writeScalar<double>("/dev/full", smallAxes<double>(), valuesOfTwelvePoints<double>(), "Tmpr");
        FAIL() << "a write to a full disk reported nothing";
    } catch (const std::runtime_error& failure) {
        EXPECT_TRUE(contains(failure.what(), "could not write all of /dev/full")) << failure.what();
        EXPECT_TRUE(contains(failure.what(), "the disk may be full")) << failure.what();
    }
    expectTheWriteFailsNamingTheFile([] { Tecplot::writeScalar<float>("/dev/full", smallAxes<float>(), valuesOfTwelvePoints<float>(), "Vx"); }, "/dev/full");
}

/// The amplitudes file is written by the same kind of writer and is held to the same rule.
TEST(TecplotWriteErrorsTest, AnAmplitudesFileThatCannotBeWrittenCompletelyIsReported) {
    if (!hasFullDevice()) GTEST_SKIP() << "needs /dev/full";
    const std::vector<std::vector<double>> oneMode = {valuesOfTwelvePoints<double>()};
    expectTheWriteFailsNamingTheFile(
        [&] { Tecplot::writeAmplitudes<double>("/dev/full", smallAxes<double>(), valuesOfTwelvePoints<double>(), oneMode, oneMode); }, "/dev/full");
}

/// A file that cannot be opened is reported as before, with its name.
TEST(TecplotWriteErrorsTest, AFileInAFolderThatDoesNotExistIsReportedWithItsName) {
    const TemporaryFolder folder;
    const std::string path = folder.inside("no_such_folder").string() + "/Tmpr.dat";
    expectTheWriteFailsNamingTheFile([&] { Tecplot::writeScalar<double>(path, smallAxes<double>(), valuesOfTwelvePoints<double>(), "Tmpr"); }, path);
}

/// A write that succeeds is as silent and as complete as it was: the check does not take anything away from the file.
TEST(TecplotWriteErrorsTest, AWriteThatSucceedsLeavesTheWholeFileAndReportsNothing) {
    const TemporaryFolder folder;
    const std::string path = folder.inside("Tmpr.dat").string();
    ASSERT_NO_THROW(Tecplot::writeScalar<double>(path, smallAxes<double>(), valuesOfTwelvePoints<double>(), "Tmpr"));
    std::ifstream in(path);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const std::string header = " VARIABLES = \"X\",\"Y\",\"Z\",\"Tmpr      \"\nZONE F=POINT, I=   3, J=   2, K=   2\n";
    EXPECT_EQ(text.size(), header.size() + 12 * 54u);
    EXPECT_EQ(text.substr(0, header.size()), header);
    EXPECT_EQ(text.substr(text.size() - 14), " 3.00000E+00 \n");
}
