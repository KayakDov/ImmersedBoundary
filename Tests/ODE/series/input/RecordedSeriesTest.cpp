/**
 * @file RecordedSeriesTest.cpp
 * @brief GoogleTest verification of RecordedSeries: that it reads the rows a Fortran program writes, from the start time on, and
 * refuses a file that is not what it says. Host only; no GPU is needed.
 */

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "ODE/series/input/RecordedSeries.h"
#include "common/TemporaryFolder.h"

using test_files::TemporaryFolder;

namespace {

/// @brief A file with the given text, in a folder of its own in the temporary directory; the folder goes with the object.
class TextFile {
public:
    /// @param text What the file holds.
    explicit TextFile(const std::string& text) : folder_("recorded_series_test_"), path_(folder_.inside("series.dat")) {
        std::ofstream(path_, std::ios::binary) << text;
    }

    /// @return The path of the file.
    std::string path() const { return path_.string(); }

private:
    TemporaryFolder folder_;
    std::filesystem::path path_;
};

/// @return A row in the way a Fortran program writes it, the numbers of one kind or the other in turn.
std::string rowOf(size_t k, double time, double first, double second) {
    char text[200];
    const char* format = k % 2 == 0 ? "   %.15f       %.15E %.15f     \n" : "   %.10f   %.15f   %.15E\n";
    std::snprintf(text, sizeof text, format, time, first, second);
    return text;
}

/// @return A file of `count` rows: the time 0.002 k, and then 0.5 k and 3 - k.
std::string linearRows(size_t count) {
    std::string text;
    for (size_t k = 0; k < count; ++k) text += rowOf(k, 0.002 * static_cast<double>(k), 0.5 * static_cast<double>(k), 3.0 - static_cast<double>(k));
    return text;
}

/// The lines of History.dat that the supervisor's program wrote, with the exponents of three digits that a Fortran E format gives.
const char* kFortranLines =
    "   12696.6900016692       2.178226368798243E-002 -0.476008790173324     \n"
    "   12696.6920016692       2.178220671379986E-002 -0.476008719560297     \n"
    "   12696.6940016692       2.178214974918084E-002 -0.476008648951726     \n"
    "   12696.6960016692       2.178209279413508E-002 -0.476008578347615     \n"
    "   12696.6980016692       2.178203584867229E-002 -0.476008507747970     \n";

}  // namespace

/// An exponent that is marked with a D, as a Fortran D edit descriptor writes it, is read like one that is marked with an E.
TEST(RecordedSeriesTest, ReadsExponentsMarkedWithD) {
    const TextFile file("0.5D+00  1.5D-3   -2.25d+02\n1.0D+00  2.5E-3   3.0D0\n");
    const RecordedSeries series = RecordedSeries::fromFile(file.path(), 0);
    ASSERT_EQ(series.rows(), 2u);
    EXPECT_EQ(series.times()[0], 0.5);
    EXPECT_EQ(series.signal(0)[0], 1.5e-3);
    EXPECT_EQ(series.signal(1)[0], -225.0);
    EXPECT_EQ(series.signal(1)[1], 3.0);
}

/// A D that does not start an exponent is refused like any other character that is not part of a number.
TEST(RecordedSeriesTest, RefusesADThatIsNotAnExponent) {
    for (const char* text : {"0.5 1.5Dx 2\n", "0.5 1.5D 2\n", "0.5 1.5D-3x 2\n", "0.5 1.5DD3 2\n"}) {
        const TextFile file(text);
        EXPECT_THROW(RecordedSeries::fromFile(file.path(), 0), std::runtime_error) << text;
    }
}

/// The lines that a Fortran program writes are read with every digit: the E format with three exponent digits, the plain format and the blanks around them.
TEST(RecordedSeriesTest, ReadsTheLinesThatAFortranProgramWrites) {
    const TextFile file(kFortranLines);
    const RecordedSeries series = RecordedSeries::fromFile(file.path(), 0);
    ASSERT_EQ(series.rows(), 5u);
    ASSERT_EQ(series.signalCount(), 2u);
    EXPECT_EQ(series.times()[0], 12696.6900016692);
    EXPECT_EQ(series.signal(0)[1], 2.178220671379986E-002);
    EXPECT_EQ(series.signal(1)[4], -0.476008507747970);
}

/// The first row read is the first whose time is not before the start time: a start on a row keeps it, one between rows takes the next row.
TEST(RecordedSeriesTest, StartsAtTheFirstRowThatIsNotBeforeTheStartTime) {
    const TextFile file(linearRows(1000));
    EXPECT_EQ(RecordedSeries::fromFile(file.path(), 0.0).rows(), 1000u);
    EXPECT_EQ(RecordedSeries::fromFile(file.path(), -5.0).rows(), 1000u);
    EXPECT_EQ(RecordedSeries::fromFile(file.path(), 0.002 * 400).signal(0).front(), 200.0) << "a start on a row keeps that row";
    EXPECT_EQ(RecordedSeries::fromFile(file.path(), 0.002 * 400 + 0.0001).signal(0).front(), 200.5) << "a start between two rows takes the later";
    EXPECT_EQ(RecordedSeries::fromFile(file.path(), 0.002 * 998).rows(), 2u);
}

/// A start time that leaves fewer than two rows is refused with a message that says so.
TEST(RecordedSeriesTest, AStartTimeThatLeavesNothingToAnalyseIsRefused) {
    const TextFile file(linearRows(100));
    EXPECT_THROW(RecordedSeries::fromFile(file.path(), 0.002 * 99.5), std::runtime_error);
    EXPECT_THROW(RecordedSeries::fromFile(file.path(), 1e9), std::runtime_error);
}

/// A file larger than one block of the reader is read whole: no row is lost or cut where the blocks meet.
TEST(RecordedSeriesTest, ReadsAFileLargerThanOneBlockWithoutLosingARow) {
    const size_t count = 120000;
    const TextFile file(linearRows(count));
    const RecordedSeries all = RecordedSeries::fromFile(file.path(), 0.0);
    ASSERT_EQ(all.rows(), count);
    for (size_t k = 0; k < count; k += 997) EXPECT_NEAR(all.signal(0)[k], 0.5 * static_cast<double>(k), 1e-9) << k;
    EXPECT_NEAR(all.signal(1).back(), 3.0 - static_cast<double>(count - 1), 1e-6);
    const RecordedSeries later = RecordedSeries::fromFile(file.path(), 0.002 * 77777);
    EXPECT_EQ(later.rows(), count - 77777);
    EXPECT_NEAR(later.signal(0).front(), 0.5 * 77777, 1e-9);
}

/// Blank lines and comment lines are skipped, and a last line without a line break is still a row.
TEST(RecordedSeriesTest, SkipsBlankAndCommentLinesAndAcceptsAMissingLastLineBreak) {
    const TextFile file("\n# time a\n  1.0  2.0 \n\n   \n! a comment\n2.0 4.0\n3.0 6.0");
    const RecordedSeries series = RecordedSeries::fromFile(file.path(), 0);
    ASSERT_EQ(series.rows(), 3u);
    EXPECT_EQ(series.signal(0)[2], 6.0);
    EXPECT_EQ(RecordedSeries::fromFile(file.path(), 1.5).rows(), 2u);
}

/// A row that does not hold what the rows before it held is refused, and the message gives the place.
TEST(RecordedSeriesTest, ARowOfTheWrongLengthIsRefusedWithItsPlace) {
    const TextFile file("1.0 2.0 3.0\n2.0 4.0\n");
    try {
        RecordedSeries::fromFile(file.path(), 0);
        FAIL() << "a short row was accepted";
    } catch (const std::runtime_error& problem) {
        EXPECT_NE(std::string(problem.what()).find("byte 12"), std::string::npos) << problem.what();
    }
}

/// Text that is not a finite number is refused, and so is a file that cannot be opened.
TEST(RecordedSeriesTest, TextThatIsNotAFiniteNumberIsRefused) {
    for (const char* bad : {"1.0 nan\n2.0 1.0\n", "1.0 inf\n2.0 1.0\n", "1.0 abc\n2.0 1.0\n", "1.0 2.0x\n2.0 1.0\n", "1.0 -\n2.0 1.0\n", "nan 1.0\n2.0 1.0\n"})
        EXPECT_THROW(RecordedSeries::fromFile(TextFile(bad).path(), 0), std::runtime_error) << bad;
    EXPECT_THROW(RecordedSeries::fromFile("/no/such/folder/file.dat", 0), std::runtime_error);
}

/// A row whose time is not later than the row before it begins a restarted run: it replaces the rows from its time on, and the
/// restart is recorded.
TEST(RecordedSeriesTest, ARestartedRunReplacesTheRowsItRepeats) {
    const RecordedSeries series = RecordedSeries::fromFile(TextFile("1 10\n2 20\n3 30\n4 40\n2.5 25\n3.5 35\n").path(), 0);
    EXPECT_EQ(series.times(), (std::vector<double>{1, 2, 2.5, 3.5}));
    EXPECT_EQ(series.signal(0), (std::vector<double>{10, 20, 25, 35}));
    ASSERT_EQ(series.restarts().size(), 1u);
    EXPECT_EQ(series.restarts()[0].reached, 4.0);
    EXPECT_EQ(series.restarts()[0].returnedTo, 2.5);
}

/// A repeated time is a restart as well: the later row replaces the earlier.
TEST(RecordedSeriesTest, ARepeatedTimeKeepsTheLaterRow) {
    const RecordedSeries series = RecordedSeries::fromFile(TextFile("1 1\n2 2\n2 3\n3 4\n").path(), 0);
    EXPECT_EQ(series.times(), (std::vector<double>{1, 2, 3}));
    EXPECT_EQ(series.signal(0), (std::vector<double>{1, 3, 4}));
    EXPECT_EQ(series.restarts().size(), 1u);
}

/// A restart that goes back to before the start time discards what was kept of the earlier run, and keeps the later run from the
/// start time on.
TEST(RecordedSeriesTest, ARestartBeforeTheStartTimeDiscardsTheEarlierRun) {
    const RecordedSeries series = RecordedSeries::fromFile(TextFile("1 10\n2 20\n3 30\n4 40\n0.5 5\n1 6\n2 7\n3 8\n3.5 9\n4 10\n").path(), 2.5);
    EXPECT_EQ(series.times(), (std::vector<double>{3, 3.5, 4}));
    EXPECT_EQ(series.signal(0), (std::vector<double>{8, 9, 10}));
    EXPECT_EQ(series.restarts().size(), 1u);
}

/// A file with no restart records none, and the rows before the start time are not parsed beyond their time.
TEST(RecordedSeriesTest, RowsBeforeTheStartTimeAreOnlyReadForTheirTime) {
    const RecordedSeries series = RecordedSeries::fromFile(TextFile("1 oops\n2 junk\n3 30\n4 40\n").path(), 2.5);
    EXPECT_EQ(series.times(), (std::vector<double>{3, 4}));
    EXPECT_TRUE(series.restarts().empty());
}

/// An explicit plus sign, which some Fortran formats print, is accepted.
TEST(RecordedSeriesTest, AcceptsAPlusSign) {
    const RecordedSeries series = RecordedSeries::fromFile(TextFile("+1.0 +2.5E+001\n+2.0 -3.0\n").path(), 0);
    EXPECT_EQ(series.signal(0)[0], 25.0);
}

/// The step is the usual time between rows, and its deviation shows a row that is not where an even step would put it.
TEST(RecordedSeriesTest, MeasuresTheStepAndHowEvenItIs) {
    const RecordedSeries even = RecordedSeries::fromFile(TextFile(linearRows(500)).path(), 0);
    EXPECT_NEAR(even.step(), 0.002, 1e-12);
    EXPECT_LT(even.largestStepDeviation(), 1e-6);
    const RecordedSeries uneven = RecordedSeries::fromColumns({0, 1, 2, 4, 5}, {{1, 1, 1, 1, 1}});
    EXPECT_EQ(uneven.step(), 1.0);
    EXPECT_NEAR(uneven.largestStepDeviation(), 1.0, 1e-12);
}

/// The longest even stretch is the whole series when the steps are even, and the longest run of even steps when a gap splits it.
TEST(RecordedSeriesTest, FindsTheLongestEvenStretch) {
    const RecordedSeries gapped = RecordedSeries::fromColumns({0, 1, 2, 3, 10, 11, 12, 13, 14, 15, 30, 31}, {{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}});
    const RecordedSeries stretch = gapped.longestEvenStretch(1e-3);
    EXPECT_EQ(stretch.times(), (std::vector<double>{10, 11, 12, 13, 14, 15}));
    EXPECT_EQ(stretch.signal(0).front(), 4.0);
    const RecordedSeries whole = RecordedSeries::fromColumns({0, 1, 2, 3}, {{0, 1, 2, 3}});
    EXPECT_EQ(whole.longestEvenStretch(1e-3).rows(), 4u);
}

/// A slice keeps the rows asked for, and the constructors refuse what cannot be a series.
TEST(RecordedSeriesTest, SlicesAndRefusesWhatIsNotASeries) {
    const RecordedSeries series = RecordedSeries::fromColumns({0, 1, 2, 3, 4}, {{10, 11, 12, 13, 14}, {0, 1, 4, 9, 16}});
    const RecordedSeries middle = series.slice(1, 4);
    ASSERT_EQ(middle.rows(), 3u);
    EXPECT_EQ(middle.times().front(), 1.0);
    EXPECT_EQ(middle.signal(1).back(), 9.0);
    EXPECT_THROW(series.slice(3, 4), std::invalid_argument);
    EXPECT_THROW(series.slice(2, 6), std::invalid_argument);
    EXPECT_THROW(RecordedSeries::fromColumns({0, 1}, {{1, 2, 3}}), std::invalid_argument);
    EXPECT_THROW(RecordedSeries::fromColumns({0, 0}, {{1, 2}}), std::invalid_argument);
}

/// The History.dat that the repository holds is made of many short runs appended one after the other, each with its clock starting
/// again; they are recognised as restarts, and what is kept has increasing times.
TEST(RecordedSeriesTest, ReadsTheHistoryFileOfTheOriginalProgram) {
    const std::filesystem::path file = std::filesystem::path(__FILE__).parent_path() / ".." / ".." / ".." / ".." / "Alex Code" / "CFDSolverModified" / "History.dat";
    if (!std::filesystem::exists(file)) GTEST_SKIP() << file.string() << " is not there";
    const RecordedSeries series = RecordedSeries::fromFile(file.string(), 0.0);
    EXPECT_GT(series.rows(), 2u);
    EXPECT_EQ(series.signalCount(), 2u);
    EXPECT_GT(series.restarts().size(), 10u);
    for (size_t i = 1; i < series.rows(); ++i) ASSERT_GT(series.times()[i], series.times()[i - 1]);
}
