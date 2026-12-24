/**
 * @file SeriesCommandLineTest.cpp
 * @brief GoogleTest verification of the seriesAnalysis program: its command line, and a whole run on a file written the way a Fortran
 * program writes History.dat. Host only; no GPU is needed.
 */

#include <gtest/gtest.h>

#include <cstdio>
#include <fstream>
#include <sstream>

#include "ODE/series/cli/SeriesCommandLine.h"
#include "common/SeriesTestSettings.h"
#include "common/TemporaryFolder.h"
#include "common/TestSignals.h"
#include "common/TextChecks.h"

using namespace series;
using namespace test_signals;
using test_files::TemporaryFolder;
using test_text::contains;

namespace {

/// @brief Writes `rows` rows of the Lorenz system, columns x and z, the way a Fortran program writes them, the clock starting at `first`.
void writeHistory(const std::string& path, size_t rows, double step, double first) {
    const RecordedSeries lorenz = lorenzSeries(rows, step);
    std::ofstream out(path);
    char line[200];
    for (size_t k = 0; k < rows; ++k) {
        std::snprintf(line, sizeof line, "   %.10f       %.15E  %.15f     \n", first + step * static_cast<double>(k), lorenz.signal(0)[k] * 1e-3, lorenz.signal(2)[k] * 1e-2);
        out << line;
    }
}

/// @return What the program writes for the command line `arguments`.
std::string runProgram(const std::vector<std::string>& arguments) {
    CommandLine line = parseCommandLine(arguments, 2);
    const AnalysisSettings quick = quickSettings();
    line.settings.dimensionReferences = quick.dimensionReferences;
    line.settings.neighborReferences = quick.neighborReferences;
    std::ostringstream out;
    runSeriesAnalysis(line, out);
    return out.str();
}

}  // namespace

/// The file and the start time come first; everything else is an option with its default.
TEST(SeriesCommandLineTest, ParsesTheFileAndTheStartTime) {
    const CommandLine line = parseCommandLine({"History.dat", "13000"}, 8);
    EXPECT_EQ(line.file, "History.dat");
    EXPECT_EQ(line.startTime, 13000.0);
    EXPECT_TRUE(line.columns.empty());
    EXPECT_EQ(line.windows, 0u);
    EXPECT_EQ(line.settings.threads, 8u);
    EXPECT_FALSE(line.settings.fitTimes.has_value());
}

/// The options are read with their values.
TEST(SeriesCommandLineTest, ParsesTheOptions) {
    const CommandLine line = parseCommandLine({"a.dat", "0.5", "--columns", "2,1", "--windows", "4", "--max-dim", "8", "--max-points", "50000", "--delay", "0.7", "--lyap-dim", "5",
                                               "--threads", "3", "--curve", "--fit-from", "0.2", "--fit-to", "1.5", "--step-tolerance", "0.01", "--delay-factor", "2"}, 8);
    EXPECT_EQ(line.columns, (std::vector<size_t>{2, 1}));
    EXPECT_EQ(line.windows, 4u);
    EXPECT_EQ(line.settings.maxEmbeddingDimension, 8u);
    EXPECT_EQ(line.settings.maxPoints, 50000u);
    EXPECT_EQ(line.settings.delayTime, 0.7);
    EXPECT_EQ(line.settings.lyapunovDimension, 5u);
    EXPECT_EQ(line.settings.threads, 3u);
    EXPECT_TRUE(line.showCurve);
    ASSERT_TRUE(line.settings.fitTimes.has_value());
    EXPECT_EQ(line.settings.fitTimes->first, 0.2);
    EXPECT_EQ(line.settings.fitTimes->second, 1.5);
    EXPECT_EQ(line.stepTolerance, 0.01);
    EXPECT_EQ(line.settings.delayFactor, 2.0);
}

/// A command line that cannot be understood is refused with a reason, and the usage text says what the options are.
TEST(SeriesCommandLineTest, RefusesWhatItCannotUnderstand) {
    EXPECT_THROW(parseCommandLine({}, 4), UsageError);
    EXPECT_THROW(parseCommandLine({"a.dat"}, 4), UsageError);
    EXPECT_THROW(parseCommandLine({"a.dat", "soon"}, 4), UsageError);
    EXPECT_THROW(parseCommandLine({"a.dat", "0", "--bogus"}, 4), UsageError);
    EXPECT_THROW(parseCommandLine({"a.dat", "0", "--windows"}, 4), UsageError);
    EXPECT_THROW(parseCommandLine({"a.dat", "0", "--windows", "1"}, 4), UsageError);
    EXPECT_THROW(parseCommandLine({"a.dat", "0", "--columns", "0"}, 4), UsageError);
    EXPECT_THROW(parseCommandLine({"a.dat", "0", "--fit-from", "1"}, 4), UsageError);
    EXPECT_THROW(parseCommandLine({"a.dat", "0", "--max-dim", "2"}, 4), UsageError);
    EXPECT_TRUE(contains(usageText(), "--windows"));
    EXPECT_TRUE(contains(usageText(), "<startTime>"));
}

/// A whole run on a file in Fortran format: the rows from the start time on are analysed, for each signal, and the report says what was found.
TEST(SeriesCommandLineTest, RunsOnAFileInFortranFormat) {
    const TemporaryFolder folder("series_command_line_test_");
    const std::string file = folder.inside("History.dat").string();
    writeHistory(file, 60000, 0.01, 12696.69);
    const std::string report = runProgram({file, "12800"});
    EXPECT_TRUE(contains(report, "Signal 1 (column 2 of the file)"));
    EXPECT_TRUE(contains(report, "Signal 2 (column 3 of the file)"));
    EXPECT_TRUE(contains(report, "Correlation dimension D2"));
    EXPECT_TRUE(contains(report, "largest Lyapunov exponent"));
    EXPECT_TRUE(contains(report, "Summary"));
    EXPECT_FALSE(contains(report, "restarted"));
}

/// Only the signals asked for are analysed.
TEST(SeriesCommandLineTest, AnalysesOnlyTheSignalsAskedFor) {
    const TemporaryFolder folder("series_command_line_test_");
    const std::string file = folder.inside("History.dat").string();
    writeHistory(file, 40000, 0.01, 12696.69);
    const std::string report = runProgram({file, "12700", "--columns", "2"});
    EXPECT_FALSE(contains(report, "Signal 1 ("));
    EXPECT_TRUE(contains(report, "Signal 2 ("));
    EXPECT_THROW(runProgram({file, "12700", "--columns", "3"}), std::runtime_error);
}

/// A restart in the file is reported, and does not stop the analysis.
TEST(SeriesCommandLineTest, ReportsARestartedRun) {
    const TemporaryFolder folder("series_command_line_test_");
    const std::string file = folder.inside("History.dat").string();
    writeHistory(file, 40000, 0.01, 12696.69);
    {
        std::ofstream append(file, std::ios::app);
        append << "   12800.0000000000       1.0E-003  0.1\n   12800.0100000000       1.1E-003  0.11\n";
    }
    const std::string report = runProgram({file, "12700"});
    EXPECT_TRUE(contains(report, "restarted"));
    EXPECT_TRUE(contains(report, "Signal 1 ("));
}

/// Rows that are not an even step apart are not analysed together: the longest even stretch is, and the report says so.
TEST(SeriesCommandLineTest, UsesTheLongestEvenStretch) {
    const TemporaryFolder folder("series_command_line_test_");
    const std::string file = folder.inside("History.dat").string();
    {
        const RecordedSeries lorenz = lorenzSeries(30000, 0.01);
        std::ofstream out(file);
        for (size_t k = 0; k < 30000; ++k) out << (k < 6000 ? 100.0 + 0.01 * static_cast<double>(k) : 1000.0 + 0.01 * static_cast<double>(k)) << " " << lorenz.signal(0)[k] << "\n";
    }
    const std::string report = runProgram({file, "0"});
    EXPECT_TRUE(contains(report, "longest even stretch"));
    EXPECT_TRUE(contains(report, "24000 rows"));
}

/// The check that the answers do not depend on the length of the record prints a table of windows, and one of growing parts of the record.
TEST(SeriesCommandLineTest, TheWindowsOptionPrintsTheTwoTables) {
    const TemporaryFolder folder("series_command_line_test_");
    const std::string file = folder.inside("History.dat").string();
    writeHistory(file, 50000, 0.01, 12696.69);
    const std::string report = runProgram({file, "12700", "--columns", "1", "--windows", "2"});
    EXPECT_TRUE(contains(report, "cut into 2 consecutive windows"));
    EXPECT_TRUE(contains(report, "the first 1/2, 2/2"));
}
